# pi-orbitidelabs

Official [Pi](https://pi.dev) package for Orbitide Labs. Connects standard upstream `pi` to a Sub2API gateway with:

- **One-time setup** via `/sub2api-login` (stores your gateway URL & API key locally in `~/.pi/agent/sub2api.json` with mode `0600`)
- **Unified model routing** across OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), Google Gemini (`/v1beta`), and local DeepSeek OpenAI Chat Completions (`/v1/chat/completions`)
- **Collapsed thinking tiers** so models appear once in `/model` while `/thinking`, `/effort`, and `Shift+Tab` expose only each model's real supported tiers
- **Automatic `NO_PROXY` bypass** for your Sub2API gateway host so local HTTP proxies do not interfere

## Quick Install

### 1. Install Pi (once)

```bash
npm install -g @earendil-works/pi-coding-agent
```

### 2. Install `pi-orbitidelabs` (once)

```bash
pi install git:github.com/Wangchentong/pi-orbitidelabs
```

*(Pre-release — installs from `main`. Run `pi update --extensions` to pull the latest updates.)*

### 3. Configure your gateway URL and API key (once)

Start Pi:

```bash
pi
```

Inside Pi, run:

```text
/sub2api-login
```

Enter the **Sub2API Base URL** and **API Key** provided by your lab administrator. Pi immediately verifies the connection, saves credentials locally (`~/.pi/agent/sub2api.json`, mode `0600`), sets `sub2api` as your default provider, and loads the live model catalog.

*(You can also pass them inline: `/sub2api-login http://<gateway-host>:<port> <your-api-key>`, or set `SUB2API_BASE_URL` and `SUB2API_API_KEY` environment variables instead.)*

## Usage

- **Switch models:** `/model`
- **Change thinking effort:** `/effort`, `/thinking`, or press `Shift+Tab`
- **Log out / clear saved credentials:** `/sub2api-logout`

## Updating

Update both Pi and this package anytime without losing your saved credentials:

```bash
npm update -g @earendil-works/pi-coding-agent
pi update --extensions
```

## Customizing Shown Models (Optional)

By default, `pi-orbitidelabs` intersects live Sub2API `/v1/models` with the curated list in `config/sub2api-models.json`. To customize the visible models locally without editing the package, create `~/.pi/agent/sub2api-models.json` (or set `PI_SUB2API_MODELS_CONFIG`):

```json
{
  "allow": [
    "deepseek-v4.1-flash-1017",
    "gpt-6.2-sol",
    "claude-opus-5-5",
    "gemini-4-neon"
  ]
}
```

Set `"allow": []` to show every chat model served by your Sub2API gateway, or use `"deny": ["pattern*"]` to hide specific models. Run `/model` in Pi to refresh immediately.
