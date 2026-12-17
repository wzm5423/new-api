package router

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/model"
	"github.com/QuantumNous/new-api/setting/billing_setting"
	"github.com/QuantumNous/new-api/setting/config"
	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

const translationPath = "/v1/realtime/translations?model=gpt-realtime-translate"

func TestRealtimeTranslation(t *testing.T) {
	h := newRelayHarness(t)
	price, ok := billing_setting.GetBillingExpr("gpt-realtime-translate")
	require.True(t, ok)
	require.NoError(t, billing_setting.SmokeTestExpr(price))
	var submitted atomic.Int64
	var attempts atomic.Int64
	upstream := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		if r.Header.Get("api-key") != "" {
			assert.Equal(t, "test-channel", r.Header.Get("api-key"))
			assert.Equal(t, "/openai/v1/realtime/translations?model=voice%2Bdeployment", r.URL.RequestURI())
		} else {
			assert.Equal(t, "Bearer test-channel", r.Header.Get("Authorization"))
			assert.Equal(t, translationPath, r.URL.RequestURI())
		}
		upgrader := websocket.Upgrader{}
		conn, err := upgrader.Upgrade(w, r, nil)
		if !assert.NoError(t, err) {
			return
		}
		defer conn.Close()
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			switch gjson.GetBytes(data, "type").String() {
			case "session.update":
				assert.Equal(t, "zh", gjson.GetBytes(data, "session.audio.output.language").Str)
				assert.Equal(t, "null", gjson.GetBytes(data, "session.audio.input.transcription").Raw)
				assert.Equal(t, "near_field", gjson.GetBytes(data, "session.audio.input.noise_reduction.type").Str)
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.updated"}`))
			case "session.input_audio_buffer.append":
				audio, err := base64.StdEncoding.DecodeString(gjson.GetBytes(data, "audio").Str)
				assert.NoError(t, err)
				submitted.Add(int64(len(audio)))
				if gjson.GetBytes(data, "event_id").Str == "drop" {
					return
				}
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.output_transcript.delta","delta":"hello","elapsed_ms":99999}`))
			case "session.close":
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.output_audio.delta","delta":"AAA="}`))
				_ = conn.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.closed"}`))
				return
			default:
				t.Errorf("unexpected event type %q", gjson.GetBytes(data, "type").Str)
				return
			}
		}
	}))
	t.Cleanup(upstream.Close)
	dialer := *websocket.DefaultDialer
	dialer.TLSClientConfig = upstream.Client().Transport.(*http.Transport).TLSClientConfig
	original := websocket.DefaultDialer
	websocket.DefaultDialer = &dialer
	t.Cleanup(func() { websocket.DefaultDialer = original })

	ch := h.newChannel(constant.ChannelTypeOpenAI, "test-channel")
	ch.BaseURL = new(upstream.URL + "/v1")
	ch.Models = "gpt-realtime-translate,gpt-4o-mini"
	h.install(t, ch)
	wsURL := "ws" + strings.TrimPrefix(h.gateway.URL, "http")
	headers := http.Header{"Authorization": {"Bearer " + relayTestToken}}
	for _, tc := range []struct {
		path   string
		header http.Header
		status int
	}{
		{translationPath, nil, http.StatusUnauthorized},
		{translationPath + "&model=other", headers, http.StatusBadRequest},
		{translationPath + "&intent=transcription", headers, http.StatusBadRequest},
		{translationPath, http.Header{"Authorization": {"Bearer " + relayTestToken}, "Origin": {"https://other.example"}}, http.StatusForbidden},
	} {
		_, resp, err := dialer.Dial(wsURL+tc.path, tc.header)
		require.Error(t, err)
		require.NotNil(t, resp)
		assert.Equal(t, tc.status, resp.StatusCode)
		_ = resp.Body.Close()
	}
	for _, path := range []string{
		"/v1/realtime?model=gpt-realtime-translate",
		"/v1/realtime/translations?model=gpt-4o-mini",
	} {
		conn, _, err := dialer.Dial(wsURL+path, headers)
		require.NoError(t, err)
		require.NoError(t, conn.SetReadDeadline(time.Now().Add(8*time.Second)))
		_, data, err := conn.ReadMessage()
		_ = conn.Close()
		require.NoError(t, err)
		assert.Equal(t, "error", gjson.GetBytes(data, "type").Str)
	}
	h.waitIdle(t)
	assert.Zero(t, attempts.Load())

	for _, tc := range []struct {
		name             string
		azure            bool
		sizes            []int
		invalid          string
		drop, disconnect bool
		balance          int
		wantBytes        int64
		wantQuota        int
	}{
		{name: "uneven chunks and trailing audio without usage", sizes: []int{2, 9598, 134400}, wantBytes: 144000, wantQuota: 850},
		{name: "azure deployment and a single chunk", azure: true, sizes: []int{144000}, wantBytes: 144000, wantQuota: 850},
		{name: "client disconnect after delivery", disconnect: true, sizes: []int{48000}, wantBytes: 48000, wantQuota: 283},
		{name: "upstream disconnect never replays", drop: true, sizes: []int{48000}, wantBytes: 48000, wantQuota: 283},
		{name: "no audio", sizes: nil},
		{name: "invalid PCM", invalid: `{"type":"session.input_audio_buffer.append","audio":"AA=="}`},
		{name: "invalid base64", invalid: `{"type":"session.input_audio_buffer.append","audio":"!"}`},
		{name: "model replacement", invalid: `{"type":"session.update","session":{"model":"other"}}`},
		{name: "unknown audio format", invalid: `{"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcmu"}}}}}`},
		{name: "additional model rejected after update", invalid: `{"type":"session.update","session":{"audio":{"input":{"transcription":{"model":"other"}}}}}`},
		{name: "insufficient token quota before next write", sizes: []int{48000, 48000}, balance: 300, wantBytes: 48000, wantQuota: 283},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.azure {
				ch.Type = constant.ChannelTypeAzure
				ch.ModelMapping = new(`{"gpt-realtime-translate":"voice+deployment"}`)
				h.install(t, ch)
				t.Cleanup(func() {
					ch.Type = constant.ChannelTypeOpenAI
					ch.ModelMapping = nil
					h.install(t, ch)
				})
			}
			if tc.balance > 0 {
				require.NoError(t, model.DB.Model(&model.Token{}).Where("id = ?", h.tokenID).Update("remain_quota", tc.balance).Error)
			}
			var before model.User
			var key model.Token
			require.NoError(t, model.DB.First(&before, h.userID).Error)
			require.NoError(t, model.DB.First(&key, h.tokenID).Error)
			initial := key.RemainQuota
			submitted.Store(0)
			previous := attempts.Load()
			conn, _, err := dialer.Dial(wsURL+translationPath, headers)
			require.NoError(t, err)
			defer conn.Close()
			require.NoError(t, conn.SetReadDeadline(time.Now().Add(8*time.Second)))
			send := func(event string) {
				t.Helper()
				require.NoError(t, conn.WriteMessage(websocket.TextMessage, []byte(event)))
			}
			read := func(want string) {
				t.Helper()
				_, data, err := conn.ReadMessage()
				require.NoError(t, err)
				require.Equal(t, want, gjson.GetBytes(data, "type").Str, string(data))
			}
			send(`{"type":"session.update","session":{"audio":{"input":{"transcription":null,"noise_reduction":{"type":"near_field"}},"output":{"language":"zh"}}}}`)
			read("session.updated")
			for i, n := range tc.sizes {
				id := "audio"
				if tc.drop {
					id = "drop"
				}
				send(`{"type":"session.input_audio_buffer.append","event_id":"` + id + `","audio":"` + base64.StdEncoding.EncodeToString(make([]byte, n)) + `"}`)
				if tc.drop || tc.balance > 0 && i > 0 {
					read("error")
					break
				}
				read("session.output_transcript.delta")
			}
			switch {
			case tc.invalid != "":
				send(tc.invalid)
				read("error")
			case tc.drop || tc.balance > 0:
			case tc.disconnect:
				require.NoError(t, conn.Close())
			default:
				send(`{"type":"session.close"}`)
				read("session.output_audio.delta")
				read("session.closed")
			}
			h.waitIdle(t)
			assert.Equal(t, previous+1, attempts.Load())
			assert.Equal(t, tc.wantBytes, submitted.Load())
			var after model.User
			require.NoError(t, model.DB.First(&after, h.userID).Error)
			require.NoError(t, model.DB.First(&key, h.tokenID).Error)
			assert.Equal(t, tc.wantQuota, before.Quota-after.Quota)
			assert.Equal(t, tc.wantQuota, initial-key.RemainQuota)
			var log model.Log
			require.NoError(t, model.LOG_DB.Where("type = ?", model.LogTypeConsume).Last(&log).Error)
			assert.Equal(t, tc.wantQuota, log.Quota)
			assert.Equal(t, "gpt-realtime-translate", log.ModelName)
			assert.Equal(t, "pcm", gjson.Get(log.Other, "audio_source").Str)
			assert.Equal(t, float64(tc.wantBytes)/48000, gjson.Get(log.Other, "audio_seconds").Float())
			assert.Zero(t, log.PromptTokens+log.CompletionTokens)
			assert.NotContains(t, log.Other, "hello")
			assert.NotContains(t, log.Other, "test-channel")
		})
	}
}

func TestRealtimeTranscription(t *testing.T) {
	h := newRelayHarness(t)
	const path = "/v1/realtime?intent=transcription"
	const update = `{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null,"transcription":{"model":"gpt-live-transcribe","language":"en"}}}}}`
	var attempts, submitted atomic.Int64
	upstream := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		assert.Equal(t, path, r.URL.RequestURI())
		assert.Equal(t, "Bearer test-channel", r.Header.Get("Authorization"))
		ws, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if !assert.NoError(t, err) {
			return
		}
		defer ws.Close()
		var turn int
		for {
			_, raw, err := ws.ReadMessage()
			if err != nil {
				return
			}
			switch gjson.GetBytes(raw, "type").Str {
			case "session.update":
				assert.Equal(t, "stt-deployment", gjson.GetBytes(raw, "session.audio.input.transcription.model").Str)
				assert.Equal(t, "en", gjson.GetBytes(raw, "session.audio.input.transcription.language").Str)
				_ = ws.WriteMessage(websocket.TextMessage, []byte(`{"type":"session.updated"}`))
			case "input_audio_buffer.append":
				data, err := base64.StdEncoding.DecodeString(gjson.GetBytes(raw, "audio").Str)
				assert.NoError(t, err)
				submitted.Add(int64(len(data)))
				_ = ws.WriteMessage(websocket.TextMessage, []byte(`{"type":"conversation.item.input_audio_transcription.delta","delta":"hello"}`))
			case "input_audio_buffer.commit":
				turn++
				if turn == 1 {
					_ = ws.WriteMessage(websocket.TextMessage, []byte(`{"type":"input_audio_buffer.committed","item_id":"a"}`))
					continue
				}
				for _, event := range []string{
					`{"type":"input_audio_buffer.committed","item_id":"b"}`,
					`{"type":"conversation.item.input_audio_transcription.completed","item_id":"b","usage":{"type":"duration","seconds":1.8}}`,
					`{"type":"conversation.item.input_audio_transcription.completed","item_id":"b","usage":{"type":"duration","seconds":0.1}}`,
					`{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","usage":{"type":"tokens","input_tokens":11,"output_tokens":3}}`,
				} {
					_ = ws.WriteMessage(websocket.TextMessage, []byte(event))
				}
			default:
				t.Error("unvalidated event reached transcription socket")
			}
		}
	}))
	defer upstream.Close()
	original := websocket.DefaultDialer
	dialer := *original
	dialer.TLSClientConfig = upstream.Client().Transport.(*http.Transport).TLSClientConfig
	websocket.DefaultDialer = &dialer
	t.Cleanup(func() { websocket.DefaultDialer = original })
	ch := h.newChannel(constant.ChannelTypeOpenAI, "test-channel")
	ch.BaseURL = &upstream.URL
	ch.Models = "gpt-live-transcribe"
	ch.ModelMapping = new(`{"gpt-live-transcribe":"stt-deployment"}`)
	h.install(t, ch)
	base := "ws" + strings.TrimPrefix(h.gateway.URL, "http")
	auth := http.Header{"Authorization": {"Bearer " + relayTestToken}}
	for _, tc := range []struct {
		path    string
		headers http.Header
		status  int
	}{
		{path, nil, 401},
		{path + "&model=gpt-4o", auth, 400},
		{path + "&intent=transcription", auth, 400},
		{path, http.Header{"Authorization": {"Bearer " + relayTestToken}, "Origin": {"https://other.example"}}, 403},
	} {
		_, resp, err := dialer.Dial(base+tc.path, tc.headers)
		require.ErrorIs(t, err, websocket.ErrBadHandshake)
		require.NotNil(t, resp)
		_ = resp.Body.Close()
		assert.Equal(t, tc.status, resp.StatusCode)
	}
	assert.Zero(t, attempts.Load())
	for _, tc := range []struct {
		name, invalid string
		sizes         []int
		quota         int
		seconds       float64
		source        string
	}{
		{"out of order and duplicate receipts", "", []int{48000, 96000}, 397, 2.8, "mixed"},
		{"disconnect before commit", "", []int{48000}, 142, 1, "pcm"},
		{"model switch", strings.Replace(update, "gpt-live-transcribe", "gpt-4o", 1), nil, 0, 0, "pcm"},
		{"format switch", strings.Replace(update, "24000", "8000", 1), nil, 0, 0, "pcm"},
		{"server VAD", strings.Replace(update, "null", `{"type":"server_vad"}`, 1), nil, 0, 0, "pcm"},
		{"empty commit", `{"type":"input_audio_buffer.commit"}`, nil, 0, 0, "pcm"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var before, after model.User
			var initial, end model.Token
			require.NoError(t, model.DB.First(&before, h.userID).Error)
			require.NoError(t, model.DB.First(&initial, h.tokenID).Error)
			submitted.Store(0)
			conn, _, err := dialer.Dial(base+path, auth)
			require.NoError(t, err)
			defer conn.Close()
			require.NoError(t, conn.SetReadDeadline(time.Now().Add(8*time.Second)))
			send := func(data string) {
				t.Helper()
				require.NoError(t, conn.WriteMessage(websocket.TextMessage, []byte(data)))
			}
			read := func(kind string) {
				t.Helper()
				_, raw, err := conn.ReadMessage()
				require.NoError(t, err)
				require.Equal(t, kind, gjson.GetBytes(raw, "type").Str, string(raw))
			}
			send(update)
			read("session.updated")
			var written int64
			for _, n := range tc.sizes {
				send(`{"type":"input_audio_buffer.append","audio":"` + base64.StdEncoding.EncodeToString(make([]byte, n)) + `"}`)
				read("conversation.item.input_audio_transcription.delta")
				written += int64(n)
				if len(tc.sizes) > 1 {
					send(`{"type":"input_audio_buffer.commit"}`)
					read("input_audio_buffer.committed")
				}
			}
			if tc.invalid != "" {
				send(tc.invalid)
				read("error")
			}
			if len(tc.sizes) > 1 {
				for range 3 {
					read("conversation.item.input_audio_transcription.completed")
				}
			}
			_ = conn.Close()
			h.waitIdle(t)
			require.NoError(t, model.DB.First(&after, h.userID).Error)
			require.NoError(t, model.DB.First(&end, h.tokenID).Error)
			assert.Equal(t, written, submitted.Load())
			assert.Equal(t, tc.quota, before.Quota-after.Quota)
			assert.Equal(t, tc.quota, initial.RemainQuota-end.RemainQuota)
			var log model.Log
			require.NoError(t, model.LOG_DB.Where("type = ?", model.LogTypeConsume).Last(&log).Error)
			assert.Equal(t, tc.quota, log.Quota)
			assert.Equal(t, "gpt-live-transcribe", log.ModelName)
			assert.Equal(t, tc.source, gjson.Get(log.Other, "audio_source").Str)
			assert.Equal(t, tc.seconds, gjson.Get(log.Other, "audio_seconds").Float())
			if len(tc.sizes) > 1 {
				assert.Equal(t, 14, log.PromptTokens+log.CompletionTokens)
			}
			assert.NotContains(t, log.Other, "hello")
		})
	}
}

func TestAudioMinutesUpload(t *testing.T) {
	h := newRelayHarness(t)
	saved := map[string]string{}
	require.NoError(t, config.GlobalConfig.SaveToDB(func(k, v string) error { saved[k] = v; return nil }))
	t.Cleanup(func() { require.NoError(t, config.GlobalConfig.LoadFromDB(saved)) })
	require.NoError(t, config.GlobalConfig.LoadFromDB(map[string]string{
		"billing_setting.billing_mode":    `{"duration-stt":"tiered_expr"}`,
		"billing_setting.billing_expr":    `{"duration-stt":"tier(\"audio\", fixed(0.0045)) * audio_minutes"}`,
		"group_ratio_setting.group_ratio": `{"default":1.2}`,
	}))
	ch := h.newChannel(constant.ChannelTypeOpenAI, "test-channel")
	ch.Models = "duration-stt"
	h.install(t, ch)
	wav := make([]byte, 144044)
	copy(wav, "RIFF")
	copy(wav[8:], "WAVEfmt ")
	copy(wav[36:], "data")
	for offset, v := range map[int]uint32{4: 144036, 16: 16, 20: 65537, 24: 24000, 28: 48000, 32: 16<<16 | 2, 40: 144000} {
		binary.LittleEndian.PutUint32(wav[offset:], v)
	}
	previous := constant.CountToken
	t.Cleanup(func() { constant.CountToken = previous })
	for _, tc := range []struct {
		usage    string
		estimate bool
		source   string
		quota    int
	}{
		{`{"type":"duration","seconds":2.4}`, true, "upstream", 108},
		{`{"type":"duration","seconds":0}`, false, "file", 135},
		{`{"type":"duration","seconds":1e30}`, true, "file", 135},
		{`{"type":"tokens","input_tokens":5,"output_tokens":2,"total_tokens":7}`, false, "file", 135},
	} {
		constant.CountToken = tc.estimate
		h.upstream.respond = func(w http.ResponseWriter, _ int, _ capturedRequest) {
			_, _ = w.Write([]byte(`{"text":"transcript","usage":` + tc.usage + `}`))
		}
		var buf bytes.Buffer
		form := multipart.NewWriter(&buf)
		require.NoError(t, form.WriteField("model", "duration-stt"))
		require.NoError(t, form.WriteField("audio_minutes", "0"))
		part, err := form.CreateFormFile("file", "input.wav")
		require.NoError(t, err)
		_, err = part.Write(wav)
		require.NoError(t, err)
		require.NoError(t, form.Close())
		path := "/v1/audio/transcriptions"
		if !tc.estimate {
			path = "/v1/audio/translations"
		}
		out := h.send(t, path, form.FormDataContentType(), buf.String())
		require.Equal(t, 200, out.status, out.body)
		assert.Equal(t, tc.quota, out.quota)
		assert.Equal(t, tc.source, gjson.Get(out.log.Other, "audio_source").Str)
		assert.Equal(t, int(gjson.Get(tc.usage, "total_tokens").Int()), out.log.PromptTokens+out.log.CompletionTokens)
	}
	for _, count := range []int{0, 1, 2} {
		var buf bytes.Buffer
		form := multipart.NewWriter(&buf)
		require.NoError(t, form.WriteField("model", "duration-stt"))
		require.NoError(t, form.WriteField("audio_minutes", "0.01"))
		payload := wav
		if count == 1 {
			payload = wav[:100] // Truncated data with a valid 3-second header.
		}
		for range count {
			part, err := form.CreateFormFile("file", "input.wav")
			require.NoError(t, err)
			_, err = part.Write(payload)
			require.NoError(t, err)
		}
		require.NoError(t, form.Close())
		out := h.send(t, "/v1/audio/transcriptions", form.FormDataContentType(), buf.String())
		assert.Equal(t, http.StatusBadRequest, out.status, out.body)
		assert.Zero(t, out.quota)
	}
}
