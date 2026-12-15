# Phone calls with Plivo or Twilio

The phone application lives in `ai-telecaller/`. The repository root's `bot.py` and Compose file are a separate WebRTC prototype. Use the commands below from `ai-telecaller/`.

## Setup

1. Keep your existing `.env`. For a new installation, copy `.env.example` to `.env` once. Configure the existing LLM, database, STT and TTS settings as usual. Add the following keys locally. Never commit a filled file.

   ```dotenv
   TELEPHONY_PROVIDER=plivo
   PLIVO_AUTH_ID=
   PLIVO_AUTH_TOKEN=
   PLIVO_PHONE_NUMBER=
   PUBLIC_BASE_URL=
   TTS_VOICE=koyal:ta-nandhini
   STT_LANGUAGE=auto
   STT_MODEL=base
   CALL_TAMIL_STT_MODEL=whisper-large-v3
   CALL_END_SILENCE_MS=800
   ```

   Use the account or subaccount that owns the number. Enter the voice-enabled rental number in international format with its country code. Set `PUBLIC_BASE_URL` to the exact external HTTPS origin, for example `https://voice.example.org`. Use the public port if nonstandard. Do not include credentials, a query, a webhook path or a trailing slash.

2. Run `docker compose up -d --build`. Compose loads this directory's `.env`. Recreate the backend and gateway after changing settings. The configuration check in the Call Center or local `GET /api/calls` only verifies local settings. It does not contact a carrier.
3. Forward public HTTPS and WSS traffic to **127.0.0.1:8081** through your TLS proxy or tunnel. The included Nginx service only forwards carrier routes. Preserve the original request path, query, body, signature headers and WebSocket upgrades. Avoid HTTP redirects and browser challenge pages. If using a temporary tunnel, update the environment and console whenever its hostname changes.
4. Keep the application and database ports private. The existing app has no operator login. An exposed `POST /api/calls/outbound` allows billable calls and the API also serves transcripts. Keep ports 8000, 3000 and 5433 off the public internet. Protect remote operator access separately. When running without Docker, reproduce the allowlist in `voice-webhooks.conf` at your own reverse proxy.

## Plivo Koyal voices

Tamil calls use short, conversational Chennai Tamil with familiar English technical terms. For example, a standalone “கேட்குதா?” gets “ஆமாங்க, நல்லா கேட்குது. சொல்லுங்க.” Greetings and audio checks skip retrieval. For business questions, Tamil aliases in `backend/services/spoken_tamil.py` help search the English index. The model still receives the caller's original words. Extend these aliases when adding products to the index.

For simple Tamil office and leadership questions, `backend/services/tamil_company.py` reads labelled fields directly from search results. Keep the office address on one line beginning with `Address:` and contact details on separate lines. Use `Name - Managing Director` or `Managing Director: Name` for leadership entries. The caller hears a clarification if the requested role is unclear. A missing owner or founder is never inferred from another job title.

Tamil calls use the selected chat provider and model, defaulting to `LLM_PROVIDER` and `LLM_MODEL` when omitted. A configured Groq key is a fallback if model configuration or key validation fails. The model provider receives conversation text and retrieved facts for generated replies. Local speech recognition still runs on the backend.

`KOYAL_TAMIL_PACE` in `.env` sets the Tamil phone voice speed. The default is `1.04`. Use `1.0` for the original pace. Values outside `0.7` to `1.2` fall back to `1.04`. Recreate the backend between calls so it regenerates the cached greetings. Browser MP3 playback uses Koyal's normal pace.

The backend uses the same Plivo account credentials for Koyal and calling. Choose **Plivo Koyal · Tamil · Nandhini** or **Kathir** in the voice settings for outbound calls. Inbound calls use `TTS_VOICE`. Use `koyal:ta-kathir` for Tamil male or `koyal:en-nisha` for Indian English. Refresh the browser after changing the backend default. Edge and Piper are still available in the selector.

Koyal bills for text submitted, including browser speech, greeting preparation and interrupted replies. Default greetings are synthesized once per worker at startup and reused. Personalized greetings are generated before dialing. Keep the backend private to prevent unauthorized use of the paid speech endpoint. If Koyal fails to prepare an outbound greeting, the backend skips the dial. Check Plivo TTS access, account balance and voice selection before trying again.

For mixed Tamil and English, write Tamil in Tamil script and leave English terms in Latin script. A Tamil sentence with English words keeps its Tamil voice. Entirely Latin sentences select Indian English. The recognition language still follows the selected call voice when `STT_LANGUAGE=auto`. The Koyal selection changes speech output only.

The [Koyal speech API](https://www.plivo.com/docs/models/text-to-speech/api/stream) returns raw 8 kHz μ-law for phone calls. Replies play as chunks arrive and an interruption closes the HTTP response. The browser receives MP3. See the [voice catalog](https://www.plivo.com/docs/models/text-to-speech/concepts/voices) for voice IDs and supported languages.

## Tamil call recognition

For offline Tamil recognition, install the pinned [Tamil IndicConformer ONNX model](https://huggingface.co/csndhanasekar/sherpa-onnx-indicconformer-ta-int8) from AI4Bharat's [Tamil checkpoint](https://huggingface.co/ai4bharat/indicconformer_stt_ta_hybrid_ctc_rnnt_large). The installer downloads about 138 MB including the vocabulary and license. It verifies SHA-256 digests. From `ai-telecaller/`, run the following before enabling the provider on a new host.

```sh
docker compose build backend
docker compose run --rm --no-deps -v ./models/indic-ta:/install -e INDIC_TAMIL_DIR=/install backend .venv/bin/python -m services.indic_tamil
```

Set `CALL_TAMIL_STT_PROVIDER=indicconformer` and `STT_LANGUAGE=auto` in `.env`. Recreate the backend and restart the webhook proxy between calls. The model directory is mounted read-only for normal use. Startup checks the files and loads the recognizer. Tamil calls use local CPU inference without sending audio to a transcription service. The language model still receives text, and Koyal still generates replies. English words in Tamil speech may come back in Tamil script. Other call languages and browser transcription retain their existing provider.

Set `CALL_TAMIL_STT_PROVIDER=default` to return to the configured STT provider. In this mode `CALL_TAMIL_STT_MODEL` controls Groq recognition for Tamil calls. [Groq bills at least ten seconds per request](https://console.groq.com/docs/speech-to-text).

The backend checks incoming frames against 1.5 seconds of recent playback and applies the bundled Silero voice detector before transcription. Silence and empty recognitions create no caller lines or agent requests. Nonempty garbled turns can prompt clarification. There is one check-in after 12 seconds of silence. Try a silent handset, speakerphone, a short yes or no, and a Tamil question with an English word. Check the caller lines before evaluating the agent response.

## Usage and costs

Open **Voice & Call → Usage & costs**. The default view is the current UTC month. Choose up to 92 inclusive calendar days and select **Apply dates**. **Download CSV** exports the displayed period with full charge precision, plus a separate snapshot section.

The backend reads Plivo on demand through `GET /api/plivo/usage?start=YYYY-MM-DD&end=YYYY-MM-DD`. Keep this operator endpoint private. It returns aggregate financial information and needs the existing Plivo credentials. The carrier webhook proxy does not publish it.

- [Usage Summary](https://www.plivo.com/docs/account/api/usage-summary) covers the entire account including subaccounts, across all pages. The total comes directly from Plivo. Average voice cost divides voice and SIP charges by their reported minutes. It excludes transcription, number rental and other charges. Daily amounts retain more precision than the rounded category cards.
- [Koyal usage](https://www.plivo.com/docs/models/text-to-speech/api/usage) includes HTTP and realtime usage without a date filter. The INR estimate uses [₹0.65 per 1,000 billed characters](https://www.plivo.com/text-to-speech/). It is displayed separately because the summary may already include these charges.
- [Account credits](https://www.plivo.com/docs/account/api/account) are in USD, independent of the usage currency. Neither the credits nor the Koyal estimate are added to reported spend. The report excludes non-Plivo providers.

## Plivo Console

1. In Voice, create or edit an **XML Application**. Choose POST for both URLs below, replacing the example origin with exactly the origin in `PUBLIC_BASE_URL`.

   | Console field | URL |
   | --- | --- |
   | Primary Answer URL | `https://voice.example.org/api/calls/plivo/answer` |
   | Hangup URL | `https://voice.example.org/api/calls/plivo/status` |

2. Save the application. In Numbers, open the rented number and assign the XML application as its voice application. Save the number. No SIP trunk, hosted XML file or separate streaming subscription is configured by this app.
3. Check voice capability, permitted destinations and account status. For an Indian caller ID, confirm the rental's compliance application is accepted before outbound testing. See [Create a Call](https://docs.plivo.com/docs/voice/api/calls) and [inbound callbacks](https://docs.plivo.com/docs/voice/concepts/callbacks).
4. Outbound calls supply their own answer, ring and hangup URLs. Both directions receive the WSS address and stream callback in XML. Leave the console URLs free of call IDs. Never paste a WSS URL into the answer field.

## Call path and compatibility

### Migration inventory

| Existing Twilio dependency | Where it now lives |
| --- | --- |
| HTTPX Basic Auth POST to Twilio's `Accounts/{sid}/Calls.json` with `Url` and `StatusCallback` | `Twilio.dial` in `services/telephony.py`. There was no Twilio SDK to remove. Plivo posts JSON to `/v1/Account/{auth_id}/Call/` using HTTPX and uses the Plivo SDK for signatures. |
| `/api/calls/twiml`, `/api/calls/turn`, `/api/calls/audio/{clip_id}.mp3` and `/api/calls/status` | Twilio-only routes in `server.py` with Gather, Say, Play and Redirect helpers in `services/call_service.py`. Plivo uses its own answer and status routes. |
| Twilio `start`, `media`, `stop` and stream SID handling | The prior standalone reader waited for synthesis and agent work. The shared reader and provider adapters now handle both media protocols, track playback completion and clear buffered output. |
| `GET /api/calls`, `POST /api/calls/outbound` and `CallCenterPage.tsx` | The endpoints remain in place. Configuration comes from `telephony`, with a legacy `twilio` key in Twilio mode. The call center displays the active carrier. |

### Runtime behavior

- Streaming calls use greetings already converted to 8 kHz μ-law. The backend prepares both default greetings in the background at startup. A call arriving during warmup may still wait for synthesis. Custom outbound greetings are generated before dialing and kept in memory for that call only, for up to three minutes. If the voice service cannot prepare usable audio, the app skips dialing and reports the error. Playback and conversation initialization run concurrently, and the first user turn waits for history initialization.
- `backend/services/telephony.py` selects one carrier per deployment. Plivo is the default even if old Twilio keys exist. A missing or invalid configuration blocks calling. There is no automatic carrier failover or dial retry. On a network timeout, check the carrier console before retrying.
- `backend/server.py` validates Plivo V3 POST requests and the WebSocket upgrade against the configured external URL. It rejects inactive providers. The socket at `/ws/call/{call_id}` also checks the start event against the stored carrier call ID. Use one backend worker for the in-process stream registry, history cache and Twilio clip cache.
- `backend/services/call_service.py` reserves the database row before dialing. The existing `call_sid` holds the initial request UUID until callbacks supply the actual CallUUID. Inbound rows use a stable UUID derived from carrier and call ID, with the caller number stored in `to_number`. The existing `provider` field still selects the LLM. No schema migration is needed.
- `call_stream.py` listens during inference and playback. `call_audio.py` converts 8 kHz mono G.711 μ-law to signed PCM WAV for Whisper. Local Whisper resamples to 16 kHz. Groq receives a WAV upload. PyAV resamples Edge MP3 or Piper WAV to raw 8 kHz μ-law before base64 playback. Playback uses checkpoints and clears the carrier buffer on interruption. The speech detector uses 20 ms windows, 200 ms of leading audio, 160 ms for interruption, at least 160 ms of speech and a configurable pause (`CALL_END_SILENCE_MS`, 800 ms in the example). A turn is capped at 30 seconds. Recognition runs per utterance. Koyal starts playback while it generates the rest of the response.
- The existing agents, scheduling, retrieval, context settings and PostgreSQL memory are shared. For English, keep the existing English voice and STT settings. For Tamil, use `STT_LANGUAGE=ta` or `auto`, `STT_MODEL=base` for local multilingual Whisper, and `TTS_VOICE=koyal:ta-nandhini`, `ta-IN-PallaviNeural` or a supported Tamil Piper voice. The local `base.en` model is English-only. Outbound voice selection overrides the environment. Select a voice suitable for the intended language. Koyal and Edge can select a matching voice based on the script of the response.
- To switch back, set `TELEPHONY_PROVIDER=twilio` and provide `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER` and the same public origin. For inbound Twilio use POST `/api/calls/twiml` and POST `/api/calls/status`. The original Twilio REST, Gather, speech turn and cached Play flow remains the default in Twilio mode. Set `TWILIO_STREAMING=true` for Connect/Stream with the shared audio worker. The old unsigned `/ws/call` endpoint is retired. Drain active calls before changing providers.

## Verification

From `ai-telecaller/backend`, run `uv run python -m unittest discover -s tests -v`. Carrier requests and voice/model services are mocked. PostgreSQL tests are skipped unless `TELEPHONY_TEST_DATABASE_URL` points to a disposable PostgreSQL database with schema creation permissions. Those tests create and drop their own unique schemas. Run `docker compose config --quiet` from `ai-telecaller/` and `npm run build` from `frontend/`.

Before a paid test, verify an unsigned POST to the configured answer URL is rejected with 403 and that the public gateway returns 404 for `/api/calls`. Use `docker compose logs backend voice-webhooks` for diagnosis. A 403 on genuine callbacks usually warrants checking the external URL, token, HTTP method and forwarded headers. A stream failure warrants checking WSS upgrade forwarding, the signed URI, stream format and backend logs. Never log the token, authorization headers or audio payloads.

Only after approval, place a controlled inbound and outbound call. Check greeting, interruption, a knowledge question, a follow-up, silence, goodbye, final status and transcript. Verify Tamil and English with the appropriate STT and voice settings. Carrier charges may apply.

## Protocol references

See the [Plivo streaming overview](https://docs.plivo.com/docs/voice-agents/audio-streaming/overview), [event reference](https://docs.plivo.com/docs/voice-agents/audio-streaming/concepts/audio-streaming-reference), [Stream XML](https://docs.plivo.com/docs/voice/xml/audio-streaming), [WebSocket signatures](https://docs.plivo.com/docs/voice-agents/audio-streaming/concepts/audio-streaming-guide), [V3 validation](https://docs.plivo.com/docs/voice/concepts/signature-validation) and [Twilio request validation](https://www.twilio.com/docs/usage/webhooks/webhooks-security).
