# Changelog

## [Unreleased]

### Added
- Dynamic `sub2api` provider extension discovering live chat models from `${SUB2API_BASE_URL}/v1/models`.
- Automatic collapsing of tier-suffixed upstream models (`-low`, `-medium`, `-high`, `-xhigh`) into single model entries whose Pi thinking tiers strictly match real upstream tiers.
- Interactive `/sub2api-login` and `/sub2api-logout` commands storing user credentials locally in `~/.pi/agent/sub2api.json` (`0600`) with live connection verification and automatic `NO_PROXY` bypass for the configured gateway host.
- `/effort` slash command alias for Pi's `/thinking` selector with strict validation against each model's real supported tiers.
- Curated default model allowlist (`config/sub2api-models.json`) with optional per-user override at `~/.pi/agent/sub2api-models.json`.
