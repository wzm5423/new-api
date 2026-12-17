package openai

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/pkg/billingexpr"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relay/requestplugin"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/QuantumNous/new-api/service"
	"github.com/gin-gonic/gin"
	"github.com/gorilla/websocket"
)

// https://developers.openai.com/api/reference/resources/realtime/translation-client-events
// https://developers.openai.com/api/docs/guides/realtime-transcription
// Both sockets take mono 24 kHz PCM16. Elapsed time in output
// events is alignment metadata, not the quantity of submitted audio.
const pcmBytesPerSecond = 24000 * 2

type meteredAudioEvent struct {
	Type    string  `json:"type"`
	EventID *string `json:"event_id,omitempty"`
	Audio   *string `json:"audio,omitempty"`
	Session *struct {
		Type                *string         `json:"type,omitempty"`
		Model               json.RawMessage `json:"model,omitempty"`
		LegacyTranscription json.RawMessage `json:"input_audio_transcription,omitempty"`
		Audio               struct {
			Input *struct {
				Transcription  json.RawMessage `json:"transcription,omitempty"`
				TurnDetection  json.RawMessage `json:"turn_detection,omitempty"`
				NoiseReduction json.RawMessage `json:"noise_reduction,omitempty"`
				Format         json.RawMessage `json:"format,omitempty"`
			} `json:"input,omitempty"`
			Output *struct {
				Language *string `json:"language,omitempty"`
			} `json:"output,omitempty"`
		} `json:"audio"`
	} `json:"session,omitempty"`
}

// Client commits are ordered. Assign each acknowledgment its submitted
// samples, then reconcile completions by item_id, which may arrive out of order.
type transcriptionTurns struct {
	configured bool
	committed  int64
	pending    []int64
	items      map[string]int64
	covered    int64
	confirmed  float64
}

func (t *transcriptionTurns) seconds(sent int64) float64 {
	return t.confirmed + float64(sent-t.covered)/pcmBytesPerSecond
}

type audioServerEvent struct {
	Type         string          `json:"type"`
	ItemID       string          `json:"item_id"`
	ContentIndex int             `json:"content_index"`
	Usage        json.RawMessage `json:"usage"`
}

func (t *transcriptionTurns) receive(e audioServerEvent, sent int64, usage *dto.RealtimeUsage) {
	if e.ItemID == "" || len(e.ItemID) > 256 {
		return
	}
	size, known := t.items[e.ItemID]
	switch e.Type {
	case "input_audio_buffer.committed":
		if !known && len(t.pending) > 0 {
			t.items[e.ItemID] = t.pending[0]
			t.pending = t.pending[1:]
		}
	case "conversation.item.input_audio_transcription.completed":
		if !known || size == 0 || e.ContentIndex != 0 {
			return
		}
		t.items[e.ItemID] = 0 // One input audio part per manual commit.
		var receipt struct {
			Type    string  `json:"type"`
			Seconds float64 `json:"seconds"`
			Input   int     `json:"input_tokens"`
			Output  int     `json:"output_tokens"`
		}
		if common.Unmarshal(e.Usage, &receipt) != nil {
			return
		}
		switch receipt.Type {
		case "duration":
			// A receipt can include rounding up to the next whole second.
			if receipt.Seconds > 0 && receipt.Seconds <= math.Ceil(float64(size)/pcmBytesPerSecond) &&
				t.seconds(sent-size)+receipt.Seconds <= billingexpr.MaxAudioSeconds {
				t.covered += size
				t.confirmed += receipt.Seconds
			}
		case "tokens":
			// Preserve reported token statistics without billing them a second time.
			remaining := math.MaxInt32 - usage.TotalTokens
			if receipt.Input >= 0 && receipt.Input <= remaining && receipt.Output >= 0 && receipt.Output <= remaining-receipt.Input {
				usage.InputTokens += receipt.Input
				usage.OutputTokens += receipt.Output
				usage.TotalTokens += receipt.Input + receipt.Output
			}
		}
	}
}

// Validate and re-encode model and format even for a repeated update.
// The client selects the authorized name, only the gateway applies mappings.
func (e *meteredAudioEvent) configureTranscription(info *relaycommon.RelayInfo) error {
	s := e.Session
	if s.Type == nil || *s.Type != "transcription" || s.Audio.Input == nil || s.Audio.Output != nil {
		return errors.New("expected a transcription input session")
	}
	in := s.Audio.Input
	if in.TurnDetection != nil && string(in.TurnDetection) != "null" {
		return errors.New("live transcription uses manual commits")
	}
	if in.Format != nil {
		var format struct {
			Type     string `json:"type"`
			Rate     int    `json:"rate"`
			Channels *int   `json:"channels,omitempty"`
		}
		if common.Unmarshal(in.Format, &format) != nil || format.Type != "audio/pcm" || format.Rate != 24000 ||
			(format.Channels != nil && *format.Channels != 1) {
			return errors.New("live transcription requires mono PCM16 at 24 kHz")
		}
		in.Format = json.RawMessage(`{"type":"audio/pcm","rate":24000}`)
	}
	var cfg map[string]json.RawMessage
	var name string
	if common.Unmarshal(in.Transcription, &cfg) != nil || common.Unmarshal(cfg["model"], &name) != nil || name != info.OriginModelName {
		return errors.New("invalid transcription model")
	}
	for field := range cfg {
		if field != "model" && strings.EqualFold(field, "model") {
			return errors.New("ambiguous transcription model")
		}
	}
	mapped, err := common.Marshal(info.UpstreamModelName)
	if err != nil {
		return err
	}
	cfg["model"] = mapped
	in.Transcription, err = common.Marshal(cfg)
	return err
}

// Re-encode only the validated fields so the provider sees the same
// audio that was measured even if the incoming JSON contained duplicate keys.
func (event *meteredAudioEvent) audioBytes(info *relaycommon.RelayInfo, turns *transcriptionTurns, sent int64) (int, error) {
	switch event.Type {
	case "session.update":
		session := event.Session
		if session == nil || event.Audio != nil || session.Model != nil || session.LegacyTranscription != nil {
			return 0, errors.New("invalid realtime session update")
		}
		if info.RealtimeTranscription {
			return 0, event.configureTranscription(info)
		}
		if session.Type != nil || session.Audio.Input != nil && session.Audio.Input.TurnDetection != nil {
			return 0, errors.New("invalid translation session settings")
		}
		// Source transcription would select an additional, unpriced model.
		if in := session.Audio.Input; in != nil {
			if in.Format != nil || (in.Transcription != nil && string(in.Transcription) != "null") {
				return 0, errors.New("translation cannot change the audio format or enable a separate transcription model")
			}
		}
		return 0, nil
	case "session.input_audio_buffer.append", "input_audio_buffer.append":
		if event.Audio == nil || info.RealtimeTranscription != (event.Type == "input_audio_buffer.append") ||
			(info.RealtimeTranscription && !turns.configured) {
			return 0, errors.New("unexpected audio input")
		}
		audio, err := base64.StdEncoding.Strict().DecodeString(*event.Audio)
		if err != nil || len(audio) == 0 || len(audio)%2 != 0 || event.Session != nil {
			return 0, errors.New("expected base64 PCM16 audio")
		}
		return len(audio), nil
	case "input_audio_buffer.commit":
		if info.RealtimeTranscription && event.Session == nil && event.Audio == nil && sent > turns.committed && len(turns.items)+len(turns.pending) < 10000 {
			return 0, nil
		}
	case "session.close":
		if info.RealtimeTranslation && event.Audio == nil && event.Session == nil {
			return 0, nil
		}
	}
	return 0, errors.New("invalid realtime audio event")
}

type audioPacket struct {
	upstream bool
	data     []byte
	err      error
}

func readAudioPackets(conn *websocket.Conn, upstream bool, packets chan<- audioPacket, done <-chan struct{}) {
	conn.SetReadLimit(4 << 20)
	for {
		kind, data, err := conn.ReadMessage()
		if kind != websocket.TextMessage {
			data = nil
		}
		select {
		case packets <- audioPacket{upstream, data, err}:
		case <-done:
			return
		}
		if err != nil {
			return
		}
	}
}

// Both readers feed a single owner of socket writes, billing and close
// state. session.close stops input but translation output continues until
// session.closed. The outer WssHelper owns socket cleanup and settlement.
func relayMeteredAudio(c *gin.Context, info *relaycommon.RelayInfo, usage *dto.RealtimeUsage) *types.NewAPIError {
	info.IsStream = true
	client, target := info.ClientWs, info.TargetWs
	packets := make(chan audioPacket)
	done := make(chan struct{})
	defer close(done)
	go readAudioPackets(client, false, packets, done)
	go readAudioPackets(target, true, packets, done)

	var writeErr error
	send := func(conn *websocket.Conn, data []byte) {
		if writeErr == nil {
			_ = conn.SetWriteDeadline(time.Now().Add(10 * time.Second))
			writeErr = conn.WriteMessage(websocket.TextMessage, data)
		}
	}
	toClient := func(data []byte) { send(client, data) }
	toTarget := func(data []byte) { send(target, data) }
	plugins := requestplugin.NewRealtime(c, info, toClient, toTarget)
	if plugins != nil {
		defer plugins.Close(info)
	}

	const idle = 2 * time.Minute
	timer := time.NewTimer(idle)
	defer timer.Stop()
	var sent int64
	turns := transcriptionTurns{items: make(map[string]int64)}
	defer func() {
		*info.BillingAudioSeconds = turns.seconds(sent)
		if turns.covered > 0 {
			info.AudioDurationSource = "mixed"
			if turns.covered == sent {
				info.AudioDurationSource = "upstream"
			}
		}
	}()
	closing := false
	for writeErr == nil {
		select {
		case <-c.Request.Context().Done():
			return nil
		case <-timer.C:
			return types.NewErrorWithStatusCode(errors.New("realtime audio timed out"), types.ErrorCodeBadResponse, http.StatusGatewayTimeout, types.ErrOptionWithSkipRetry())
		case packet := <-packets:
			if packet.err != nil {
				if !packet.upstream {
					return nil
				}
				return types.NewError(errors.New("realtime audio upstream closed unexpectedly"), types.ErrorCodeBadResponse, types.ErrOptionWithSkipRetry())
			}
			if !closing {
				timer.Reset(idle)
			}
			if packet.upstream {
				var event audioServerEvent
				if common.Unmarshal(packet.data, &event) != nil || event.Type == "" {
					return types.NewError(errors.New("invalid audio server event"), types.ErrorCodeBadResponse, types.ErrOptionWithSkipRetry())
				}
				if event.Type == "error" || event.Type == "session.error" || event.Type == "conversation.item.input_audio_transcription.failed" {
					return types.NewError(errors.New("realtime audio upstream returned an error"), types.ErrorCodeBadResponse, types.ErrOptionWithSkipRetry())
				}
				if info.RealtimeTranscription {
					turns.receive(event, sent, usage)
				}
				if event.Type == "session.output_audio.delta" || event.Type == "session.output_transcript.delta" || event.Type == "conversation.item.input_audio_transcription.delta" {
					info.SetFirstResponseTime()
				}
				if plugins != nil {
					plugins.ServerEvent(event.Type, packet.data, nil, 0)
				} else {
					toClient(packet.data)
				}
				if event.Type == "session.closed" {
					return nil
				}
				continue
			}
			if closing {
				// Do not let a duplicate close or late append truncate the tail.
				continue
			}
			var event meteredAudioEvent
			if common.Unmarshal(packet.data, &event) != nil {
				return types.NewErrorWithStatusCode(errors.New("invalid realtime audio client event"), types.ErrorCodeInvalidRequest, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
			}
			if plugins != nil {
				patched, drop := plugins.ClientEvent(event.Type, packet.data)
				if drop {
					continue
				}
				if patched != nil {
					event = meteredAudioEvent{}
					if common.Unmarshal(patched, &event) != nil {
						return types.NewError(errors.New("invalid patched realtime audio event"), types.ErrorCodeInvalidRequest, types.ErrOptionWithSkipRetry())
					}
				}
			}
			n, err := event.audioBytes(info, &turns, sent)
			if err != nil {
				return types.NewErrorWithStatusCode(err, types.ErrorCodeInvalidRequest, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
			}
			raw, err := common.Marshal(event)
			if err != nil {
				return types.NewError(err, types.ErrorCodeInvalidRequest, types.ErrOptionWithSkipRetry())
			}
			next := sent + int64(n)
			seconds := turns.seconds(next)
			if next > billingexpr.MaxAudioSeconds*pcmBytesPerSecond || seconds > billingexpr.MaxAudioSeconds {
				return types.NewErrorWithStatusCode(errors.New("audio duration limit exceeded"), types.ErrorCodeInvalidRequest, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
			}

			if n != 0 {
				if err := service.ReserveAudioDuration(info, seconds); err != nil {
					return err
				}
			}
			toTarget(raw)
			if writeErr == nil {
				sent = next
				if info.RealtimeTranscription {
					switch event.Type {
					case "session.update":
						turns.configured = true
					case "input_audio_buffer.commit":
						turns.pending = append(turns.pending, sent-turns.committed)
						turns.committed = sent
					}
				}
			}
			if event.Type == "session.close" {
				closing = true
				timer.Reset(20 * time.Second)
			}
		}
	}
	return types.NewError(errors.New("realtime audio write failed"), types.ErrorCodeBadResponse, types.ErrOptionWithSkipRetry())
}
