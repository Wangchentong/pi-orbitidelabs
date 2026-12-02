import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type AssistantMessageEventStream,
	type Model,
	type ModelThinkingLevel,
	type SimpleStreamOptions,
	type ThinkingLevel,
	type ThinkingLevelMap,
	type TranscriptContext,
	anthropicMessagesApi,
	clampThinkingLevel,
	createAssistantMessageEventStream,
	getSupportedThinkingLevels,
	googleGenerativeAIApi,
} from "@earendil-works/pi-ai/compat";
import { getBuiltinModels } from "@earendil-works/pi-ai/providers/all";
import type { ExtensionAPI, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

const FETCH_TIMEOUT_MS = 8000;
const SUB2API_TIERED_API = "sub2api-tiered";
const PREFERRED_DEFAULT_MODELS = ["gpt-6.2-sol", "deepseek-v4.1-flash-1017", "claude-opus-5-5", "gemini-4-neon"];

const ALL_THINKING_LEVELS: readonly ModelThinkingLevel[] = [
	"off",
	"minimal",
	"low",
	"medium",
	"high",
	"xhigh",
	"max",
];

const TIER_SUFFIX_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;
type SuffixThinkingLevel = (typeof TIER_SUFFIX_LEVELS)[number];

const TIER_SUFFIX_RE = /^(.+)-(minimal|low|medium|high|xhigh|max)$/i;

const NON_CHAT_PATTERNS = [
	/^gpt-image-/i,
	/-(audio|realtime)-/i,
	/^codex-auto-review$/i,
	/(embedding|whisper|moderation|tts|stt|imagine|video)/i,
	/-tiered$/i,
];

interface SavedSub2APIConfig {
	baseUrl?: string;
	apiKey?: string;
}

interface ResolvedConnection {
	baseUrl: string;
	apiKey: string;
	keyFromEnv: boolean;
}

interface Sub2APIModelFilterConfig {
	allow?: string[];
	deny?: string[];
}

interface Sub2APIModelEntry {
	id?: string;
	display_name?: string;
}

interface Sub2APIModelsResponse {
	data?: Sub2APIModelEntry[];
}

interface TieredRoute {
	backend: "anthropic" | "google";
	baseUrl: string;
	tiers: Map<SuffixThinkingLevel, string>;
	fallbackId?: string;
}

interface CollapsedEntry {
	id: string;
	tiers: Map<SuffixThinkingLevel, string>;
	hasBareId: boolean;
}

function getAgentDir(): string {
	const fromEnv = process.env.PI_CODING_AGENT_DIR?.trim();
	if (fromEnv) return path.resolve(fromEnv);
	return path.join(os.homedir(), ".pi", "agent");
}

function getSavedConfigPath(): string {
	return path.join(getAgentDir(), "sub2api.json");
}

function normalizeBaseUrl(raw: string): string {
	return raw.trim().replace(/\/+$/, "").replace(/\/v1(?:beta)?$/, "");
}

function validateBaseUrl(raw: string): string {
	const normalized = normalizeBaseUrl(raw);
	let parsed: URL;
	try {
		parsed = new URL(normalized);
	} catch {
		throw new Error(`Invalid URL "${raw}". Expected http://<host>:<port> or https://<host>.`);
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported URL protocol "${parsed.protocol}". Use http:// or https://.`);
	}
	return normalized;
}

function ensureNoProxyForBaseUrl(baseUrl: string): void {
	if (!baseUrl) return;
	let host: string;
	try {
		host = new URL(baseUrl).hostname;
	} catch {
		return;
	}
	if (!host) return;

	const current = process.env.NO_PROXY || process.env.no_proxy || "";
	const items = current
		.split(",")
		.map((s) => s.trim())
		.filter(Boolean);
	if (!items.some((item) => item.toLowerCase() === host.toLowerCase())) {
		items.push(host);
	}
	const updated = items.join(",");
	process.env.NO_PROXY = updated;
	process.env.no_proxy = updated;
}

function loadSavedConfig(): SavedSub2APIConfig {
	const cfgPath = getSavedConfigPath();
	if (!fs.existsSync(cfgPath)) return {};
	try {
		const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as SavedSub2APIConfig;
		return parsed && typeof parsed === "object" ? parsed : {};
	} catch {
		return {};
	}
}

function saveUserConfig(baseUrl: string, apiKey: string): string {
	const cfgPath = getSavedConfigPath();
	fs.mkdirSync(path.dirname(cfgPath), { recursive: true });
	const payload = JSON.stringify({ baseUrl, apiKey }, null, 2) + "\n";
	fs.writeFileSync(cfgPath, payload, { encoding: "utf8", mode: 0o600 });
	try {
		fs.chmodSync(cfgPath, 0o600);
	} catch {
		// chmod may be a no-op on Windows.
	}
	return cfgPath;
}

function deleteSavedConfig(): boolean {
	const cfgPath = getSavedConfigPath();
	if (!fs.existsSync(cfgPath)) return false;
	fs.unlinkSync(cfgPath);
	return true;
}

function updateDefaultSettings(defaultModelId?: string): void {
	const settingsPath = path.join(getAgentDir(), "settings.json");
	let settings: Record<string, unknown> = {};
	if (fs.existsSync(settingsPath)) {
		try {
			const parsed = JSON.parse(fs.readFileSync(settingsPath, "utf8")) as Record<string, unknown>;
			if (parsed && typeof parsed === "object") {
				settings = parsed;
			}
		} catch {
			return;
		}
	}
	settings.defaultProvider = "sub2api";
	if (defaultModelId) {
		settings.defaultModel = defaultModelId;
	}
	fs.mkdirSync(path.dirname(settingsPath), { recursive: true });
	fs.writeFileSync(settingsPath, JSON.stringify(settings, null, 2) + "\n", "utf8");
}

function resolveConnection(): ResolvedConnection {
	const saved = loadSavedConfig();
	const envUrl = process.env.SUB2API_BASE_URL?.trim() || "";
	const envKey = process.env.SUB2API_API_KEY?.trim() || "";
	const rawUrl = envUrl || saved.baseUrl?.trim() || "";
	const baseUrl = rawUrl ? normalizeBaseUrl(rawUrl) : "";
	const apiKey = envKey || saved.apiKey?.trim() || "";
	if (baseUrl) {
		ensureNoProxyForBaseUrl(baseUrl);
	}
	return {
		baseUrl,
		apiKey,
		keyFromEnv: Boolean(envKey),
	};
}

/**
 * Encode a literal API key using Pi's ProviderConfig static-key rules:
 * `$$` escapes `$`, and `$!` escapes a leading `!`.
 */
function encodeStaticApiKey(rawKey: string): string {
	let encoded = rawKey.replace(/\$/g, "$$$$");
	if (encoded.startsWith("!")) {
		encoded = `$${encoded}`;
	}
	return encoded;
}

function isChatModelId(id: string): boolean {
	return !NON_CHAT_PATTERNS.some((re) => re.test(id));
}

function resolveFilterConfigPath(): string | null {
	const candidates: string[] = [];
	if (process.env.PI_SUB2API_MODELS_CONFIG?.trim()) {
		candidates.push(process.env.PI_SUB2API_MODELS_CONFIG.trim());
	}
	candidates.push(path.join(getAgentDir(), "sub2api-models.json"));
	if (process.env.LLM_INFRA_CONFIG?.trim()) {
		candidates.push(path.join(process.env.LLM_INFRA_CONFIG.trim(), "pi-dev", "sub2api-models.json"));
	}
	try {
		const selfRealPath = fs.realpathSync(fileURLToPath(import.meta.url));
		candidates.push(path.resolve(path.dirname(selfRealPath), "..", "config", "sub2api-models.json"));
		candidates.push(path.resolve(path.dirname(selfRealPath), "..", "sub2api-models.json"));
	} catch {
		// Ignore if module path cannot be resolved.
	}
	for (const candidate of candidates) {
		if (fs.existsSync(candidate)) {
			return candidate;
		}
	}
	return null;
}

function loadModelFilterConfig(): Sub2APIModelFilterConfig | null {
	const cfgPath = resolveFilterConfigPath();
	if (!cfgPath) return null;
	try {
		const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as Sub2APIModelFilterConfig;
		return parsed && typeof parsed === "object" ? parsed : null;
	} catch {
		return null;
	}
}

function patternToRegex(pattern: string): RegExp {
	const escaped = pattern.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*");
	return new RegExp(`^${escaped}$`, "i");
}

function compilePatterns(patterns?: string[]): RegExp[] {
	if (!Array.isArray(patterns) || patterns.length === 0) return [];
	return patterns
		.map((p) => (typeof p === "string" ? p.trim() : ""))
		.filter(Boolean)
		.map(patternToRegex);
}

function fetchSub2APIModelIds(baseUrl: string, apiKey: string, signal?: AbortSignal): Promise<string[]> {
	return new Promise((resolve, reject) => {
		if (!baseUrl || !apiKey) {
			resolve([]);
			return;
		}
		if (signal?.aborted) {
			reject(new Error("aborted"));
			return;
		}
		const url = new URL(`${baseUrl}/v1/models`);
		const client = url.protocol === "https:" ? https : http;
		const req = client.request(
			url,
			{
				method: "GET",
				headers: {
					Authorization: `Bearer ${apiKey}`,
					Accept: "application/json",
				},
				timeout: FETCH_TIMEOUT_MS,
			},
			(res) => {
				const chunks: Buffer[] = [];
				res.on("data", (chunk: Buffer) => chunks.push(chunk));
				res.on("end", () => {
					const body = Buffer.concat(chunks).toString("utf8");
					if (!res.statusCode || res.statusCode < 200 || res.statusCode >= 300) {
						reject(new Error(`Sub2API /v1/models returned HTTP ${res.statusCode ?? "unknown"}`));
						return;
					}
					try {
						const parsed = JSON.parse(body) as Sub2APIModelsResponse;
						const ids = (parsed.data ?? [])
							.map((entry) => (typeof entry?.id === "string" ? entry.id.trim() : ""))
							.filter((id) => id.length > 0 && isChatModelId(id));
						resolve([...new Set(ids)]);
					} catch (err) {
						reject(err);
					}
				});
			},
		);

		const onAbort = () => {
			req.destroy(new Error("aborted"));
		};
		signal?.addEventListener("abort", onAbort, { once: true });
		req.on("timeout", () => req.destroy(new Error("Sub2API /v1/models request timed out")));
		req.on("error", (err) => {
			signal?.removeEventListener("abort", onAbort);
			reject(err);
		});
		req.on("close", () => {
			signal?.removeEventListener("abort", onAbort);
		});
		req.end();
	});
}

function buildBuiltinIndex() {
	const index = new Map<string, ReturnType<typeof getBuiltinModels>[number]>();
	for (const providerId of ["deepseek", "openai", "anthropic", "google"] as const) {
		try {
			for (const model of getBuiltinModels(providerId)) {
				if (!index.has(model.id)) {
					index.set(model.id, model);
				}
			}
		} catch {
			// Ignore if a built-in catalog is absent in a custom build.
		}
	}
	return index;
}

function findBuiltinMeta(
	id: string,
	index: Map<string, ReturnType<typeof getBuiltinModels>[number]>,
): ReturnType<typeof getBuiltinModels>[number] | undefined {
	const direct = index.get(id);
	if (direct) return direct;

	const strippedTier = id.replace(/-(minimal|low|medium|high|xhigh|max|tiered)$/i, "");
	if (strippedTier !== id) {
		const hit = index.get(strippedTier) ?? index.get(`${strippedTier}-preview`);
		if (hit) return hit;
	}

	const strippedDate = id.replace(/-\d{4}-\d{2}-\d{2}$/, "").replace(/-chat-latest$/, "");
	if (strippedDate !== id) {
		const hit = index.get(strippedDate);
		if (hit) return hit;
	}

	if (id.startsWith("deepseek-")) {
		return index.get("deepseek-flash");
	}
	if (id === "gemini-3-flash") {
		return index.get("gemini-3-flash-preview");
	}
	return undefined;
}

function collapseTieredModels(rawIds: string[], denyRules: RegExp[]): CollapsedEntry[] {
	const entries = new Map<string, CollapsedEntry>();

	const getOrCreate = (baseId: string): CollapsedEntry => {
		let entry = entries.get(baseId);
		if (!entry) {
			entry = { id: baseId, tiers: new Map(), hasBareId: false };
			entries.set(baseId, entry);
		}
		return entry;
	};

	for (const rawId of rawIds) {
		if (denyRules.some((re) => re.test(rawId))) continue;
		const match = TIER_SUFFIX_RE.exec(rawId);
		if (match) {
			const baseId = match[1];
			const tier = match[2].toLowerCase() as SuffixThinkingLevel;
			getOrCreate(baseId).tiers.set(tier, rawId);
		} else {
			getOrCreate(rawId).hasBareId = true;
		}
	}

	return [...entries.values()].filter((entry) => !denyRules.some((re) => re.test(entry.id)));
}

function applyAllowFilter(entries: CollapsedEntry[], allowRules: RegExp[]): CollapsedEntry[] {
	if (allowRules.length === 0) return entries;
	const ordered: CollapsedEntry[] = [];
	const seen = new Set<string>();
	for (const re of allowRules) {
		for (const entry of entries) {
			if (!seen.has(entry.id) && re.test(entry.id)) {
				seen.add(entry.id);
				ordered.push(entry);
			}
		}
	}
	return ordered;
}

function buildStrictTieredThinkingMap(tiers: Map<SuffixThinkingLevel, string>): ThinkingLevelMap {
	const map: ThinkingLevelMap = {
		off: null,
		minimal: null,
		low: null,
		medium: null,
		high: null,
		xhigh: null,
		max: null,
	};
	for (const tier of TIER_SUFFIX_LEVELS) {
		if (tiers.has(tier)) {
			map[tier] = tier;
		}
	}
	return map;
}

function toProviderModel(
	entry: CollapsedEntry,
	baseUrl: string,
	index: Map<string, ReturnType<typeof getBuiltinModels>[number]>,
	tieredRoutes: Map<string, TieredRoute>,
): ProviderModelConfig {
	const { id, tiers, hasBareId } = entry;
	const builtin = findBuiltinMeta(id, index);
	const zeroCost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

	// DeepSeek V4.1 Flash via Sub2API -> OpenAI Chat Completions (/v1/chat/completions).
	// DeepSeek V4.1 tokenizer supports exactly: "none" (off), "low", "high", "xhigh", "max".
	if (id.startsWith("deepseek-")) {
		return {
			type: "chat",
			id,
			name:
				id === "deepseek-v4.1-flash-1017" || id === "deepseek-flash"
					? "DeepSeek V4.1 Flash (Sub2API)"
					: `${id} (Sub2API)`,
			api: "openai-completions",
			baseUrl: `${baseUrl}/v1`,
			reasoning: true,
			thinkingLevelMap: {
				off: "none",
				minimal: null,
				low: "low",
				medium: null,
				high: "high",
				xhigh: "xhigh",
				max: "max",
			},
			input: builtin?.input ?? ["text", "image"],
			inputLimits: builtin?.inputLimits,
			cost: zeroCost,
			contextWindow: builtin?.contextWindow ?? 1_000_000,
			maxTokens: builtin?.maxTokens ?? 384_000,
			compat: {
				thinkingFormat: "openai",
				supportsReasoningEffort: true,
				supportsStore: false,
				maxTokensField: "max_tokens",
				requiresReasoningContentOnAssistantMessages: true,
				supportsStrictMode: true,
				supportsMidConvoSystemMessages: true,
			},
		};
	}

	// Anthropic Messages models via Sub2API.
	if (id.startsWith("claude-") || id.startsWith("gpt-oss-")) {
		const isTiered = tiers.size > 0;
		if (isTiered) {
			tieredRoutes.set(id, {
				backend: "anthropic",
				baseUrl,
				tiers,
				fallbackId: hasBareId ? id : undefined,
			});
		}
		return {
			type: "chat",
			id,
			name: `${id} (Sub2API)`,
			api: isTiered ? SUB2API_TIERED_API : "anthropic-messages",
			baseUrl,
			reasoning: isTiered ? true : (builtin?.reasoning ?? true),
			thinkingLevelMap: isTiered ? buildStrictTieredThinkingMap(tiers) : builtin?.thinkingLevelMap,
			input: builtin?.input ?? ["text", "image"],
			inputLimits: builtin?.inputLimits,
			cost: builtin?.cost ?? zeroCost,
			contextWindow: builtin?.contextWindow ?? 1_000_000,
			maxTokens: builtin?.maxTokens ?? 128_000,
		};
	}

	// Google Gemini models via Sub2API.
	if (id.startsWith("gemini-")) {
		const isTiered = tiers.size > 0;
		const googleBaseUrl = `${baseUrl}/v1beta`;
		if (isTiered) {
			tieredRoutes.set(id, {
				backend: "google",
				baseUrl: googleBaseUrl,
				tiers,
				fallbackId: hasBareId ? id : undefined,
			});
		}
		return {
			type: "chat",
			id,
			name: `${id} (Sub2API)`,
			api: isTiered ? SUB2API_TIERED_API : "google-generative-ai",
			baseUrl: googleBaseUrl,
			reasoning: isTiered ? true : (builtin?.reasoning ?? true),
			thinkingLevelMap: isTiered ? buildStrictTieredThinkingMap(tiers) : builtin?.thinkingLevelMap,
			input: builtin?.input ?? ["text", "image"],
			inputLimits: builtin?.inputLimits,
			cost: builtin?.cost ?? zeroCost,
			contextWindow: builtin?.contextWindow ?? 1_048_576,
			maxTokens: builtin?.maxTokens ?? 65_536,
		};
	}

	// OpenAI Responses models via Sub2API.
	return {
		type: "chat",
		id,
		name: `${id} (Sub2API)`,
		api: "openai-responses",
		baseUrl: `${baseUrl}/v1`,
		reasoning: builtin?.reasoning ?? true,
		thinkingLevelMap: builtin?.thinkingLevelMap,
		input: builtin?.input ?? ["text", "image"],
		inputLimits: builtin?.inputLimits,
		cost: builtin?.cost ?? zeroCost,
		contextWindow: builtin?.contextWindow ?? 400_000,
		maxTokens: builtin?.maxTokens ?? 128_000,
	};
}

function rewriteContextModelId(
	context: TranscriptContext,
	provider: string,
	api: Api,
	logicalModelId: string,
	upstreamModelId: string,
): TranscriptContext {
	return {
		...context,
		messages: context.messages.map((msg) => {
			if (msg.role === "assistant" && msg.provider === provider && msg.api === api && msg.model === logicalModelId) {
				return { ...msg, model: upstreamModelId };
			}
			return msg;
		}),
	};
}

function normalizeEventModel(event: AssistantMessageEvent, logicalModelId: string, logicalApi: Api): AssistantMessageEvent {
	const patch = (msg: AssistantMessage): AssistantMessage => ({
		...msg,
		model: logicalModelId,
		api: logicalApi,
	});
	if ("partial" in event && event.partial) {
		return { ...event, partial: patch(event.partial) };
	}
	if (event.type === "done") {
		return { ...event, message: patch(event.message) };
	}
	if (event.type === "error") {
		return { ...event, error: patch(event.error) };
	}
	return event;
}

function pickDefaultModelId(models: ProviderModelConfig[]): string | undefined {
	const ids = new Set(models.map((m) => m.id));
	for (const preferred of PREFERRED_DEFAULT_MODELS) {
		if (ids.has(preferred)) return preferred;
	}
	return models[0]?.id;
}

export default async function (pi: ExtensionAPI) {
	const builtinIndex = buildBuiltinIndex();
	let tieredRoutes = new Map<string, TieredRoute>();
	let activeConnection = resolveConnection();

	const discoverModels = async (
		conn: ResolvedConnection = resolveConnection(),
		signal?: AbortSignal,
	): Promise<ProviderModelConfig[]> => {
		activeConnection = conn;
		if (!conn.baseUrl || !conn.apiKey) {
			tieredRoutes = new Map();
			return [];
		}
		const rawIds = await fetchSub2APIModelIds(conn.baseUrl, conn.apiKey, signal);
		const filter = loadModelFilterConfig();
		const allowRules = compilePatterns(filter?.allow);
		const denyRules = compilePatterns(filter?.deny);
		const collapsed = applyAllowFilter(collapseTieredModels(rawIds, denyRules), allowRules);

		const nextRoutes = new Map<string, TieredRoute>();
		const models = collapsed.map((entry) => toProviderModel(entry, conn.baseUrl, builtinIndex, nextRoutes));
		tieredRoutes = nextRoutes;
		return models;
	};

	const streamSub2APITiered = (
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): AssistantMessageEventStream => {
		const stream = createAssistantMessageEventStream();

		(async () => {
			try {
				const route = tieredRoutes.get(model.id);
				if (!route) {
					throw new Error(`Sub2API tiered route not found for model ${model.id}. Run /sub2api-login or /model to refresh.`);
				}

				const requestedLevel: ModelThinkingLevel = options?.reasoning ?? "medium";
				const clamped = clampThinkingLevel(model, requestedLevel);
				const resolvedTier = clamped !== "off" ? (clamped as SuffixThinkingLevel) : undefined;
				const upstreamId =
					(resolvedTier ? route.tiers.get(resolvedTier) : undefined) ??
					route.fallbackId ??
					route.tiers.values().next().value;

				if (!upstreamId) {
					throw new Error(`No upstream Sub2API tier available for ${model.id} (requested: ${requestedLevel})`);
				}

				const mappedContext = rewriteContextModelId(context, model.provider, model.api, model.id, upstreamId);
				const targetModel = {
					...model,
					id: upstreamId,
					baseUrl: route.baseUrl,
				};
				const streamOptions: SimpleStreamOptions = {
					...options,
					apiKey: options?.apiKey || activeConnection.apiKey,
					reasoning: resolvedTier as ThinkingLevel | undefined,
				};

				const innerStream =
					route.backend === "anthropic"
						? anthropicMessagesApi().streamSimple(
								targetModel as unknown as Model<"anthropic-messages">,
								mappedContext,
								streamOptions,
							)
						: googleGenerativeAIApi().streamSimple(
								targetModel as unknown as Model<"google-generative-ai">,
								mappedContext,
								streamOptions,
							);

				for await (const event of innerStream) {
					stream.push(normalizeEventModel(event, model.id, model.api));
				}
				stream.end();
			} catch (error) {
				stream.push({
					type: "error",
					reason: "error",
					error: {
						role: "assistant",
						content: [],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 0,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
						stopReason: "error",
						errorMessage: error instanceof Error ? error.message : String(error),
						timestamp: Date.now(),
					},
				});
				stream.end();
			}
		})();

		return stream;
	};

	const registerSub2APIProvider = (conn: ResolvedConnection, models: ProviderModelConfig[]) => {
		const providerBaseUrl = conn.baseUrl ? `${conn.baseUrl}/v1` : "http://127.0.0.1:8080/v1";
		const apiKeyConfig = conn.keyFromEnv
			? "${SUB2API_API_KEY}"
			: conn.apiKey
				? encodeStaticApiKey(conn.apiKey)
				: "${SUB2API_API_KEY}";

		pi.registerProvider("sub2api", {
			name: "Sub2API",
			baseUrl: providerBaseUrl,
			apiKey: apiKeyConfig,
			api: SUB2API_TIERED_API,
			models,
			streamSimple: streamSub2APITiered,
			refreshModels: async (context) => {
				return discoverModels(resolveConnection(), context.signal);
			},
		});
	};

	let initialModels: ProviderModelConfig[] = [];
	if (activeConnection.baseUrl && activeConnection.apiKey) {
		try {
			initialModels = await discoverModels(activeConnection);
		} catch {
			initialModels = [];
		}
	}
	registerSub2APIProvider(activeConnection, initialModels);

	pi.on("session_start", (_event, ctx) => {
		const conn = resolveConnection();
		if (!conn.baseUrl || !conn.apiKey) {
			ctx.ui.notify(
				"Sub2API not configured yet. Run /sub2api-login to enter your gateway URL and API key.",
				"info",
			);
		}
	});

	// One-time interactive login storing URL + API key locally in ~/.pi/agent/sub2api.json (0600).
	pi.registerCommand("sub2api-login", {
		description: "Configure Sub2API gateway URL and API key (saved locally with 0600 permissions)",
		handler: async (args, ctx) => {
			const saved = loadSavedConfig();
			const parts = args.trim().split(/\s+/).filter(Boolean);
			let rawUrl = parts[0] ?? "";
			let rawKey = parts[1] ?? "";

			if (!rawUrl) {
				if (!ctx.hasUI) {
					ctx.ui.notify("Usage: /sub2api-login <sub2api-base-url> <api-key>", "warning");
					return;
				}
				const existingUrl = process.env.SUB2API_BASE_URL?.trim() || saved.baseUrl || "";
				const enteredUrl = await ctx.ui.input(
					"Sub2API Base URL (e.g. http://gateway-host:18080)",
					existingUrl || "http://",
				);
				if (!enteredUrl?.trim()) {
					ctx.ui.notify("Sub2API login cancelled.", "info");
					return;
				}
				rawUrl = enteredUrl.trim();
			}

			let validatedUrl: string;
			try {
				validatedUrl = validateBaseUrl(rawUrl);
			} catch (err) {
				ctx.ui.notify(err instanceof Error ? err.message : String(err), "error");
				return;
			}

			if (!rawKey) {
				if (!ctx.hasUI) {
					ctx.ui.notify("Usage: /sub2api-login <sub2api-base-url> <api-key>", "warning");
					return;
				}
				const enteredKey = await ctx.ui.input("Sub2API API Key (from your lab admin)", "sk-...");
				if (!enteredKey?.trim()) {
					ctx.ui.notify("Sub2API login cancelled.", "info");
					return;
				}
				rawKey = enteredKey.trim();
			}

			ensureNoProxyForBaseUrl(validatedUrl);
			const nextConn: ResolvedConnection = {
				baseUrl: validatedUrl,
				apiKey: rawKey,
				keyFromEnv: false,
			};

			let discovered: ProviderModelConfig[];
			try {
				discovered = await discoverModels(nextConn);
			} catch (err) {
				ctx.ui.notify(
					`Failed to connect to ${validatedUrl}: ${err instanceof Error ? err.message : String(err)}`,
					"error",
				);
				return;
			}

			if (discovered.length === 0) {
				ctx.ui.notify(
					`Connected to ${validatedUrl}, but no chat models matched the active catalog/filter.`,
					"warning",
				);
				return;
			}

			const savedPath = saveUserConfig(validatedUrl, rawKey);
			const defaultModelId = pickDefaultModelId(discovered);
			updateDefaultSettings(defaultModelId);
			registerSub2APIProvider(nextConn, discovered);

			if (defaultModelId) {
				const target = ctx.modelRegistry.find("sub2api", defaultModelId);
				if (target) {
					await pi.setModel(target);
				}
			}

			ctx.ui.notify(
				`Sub2API configured (${discovered.length} models loaded, saved to ${savedPath}). Use /model to switch.`,
				"info",
			);
		},
	});

	pi.registerCommand("sub2api-logout", {
		description: "Remove saved local Sub2API URL and API key (~/.pi/agent/sub2api.json)",
		handler: async (_args, ctx) => {
			const removed = deleteSavedConfig();
			const envConn = resolveConnection();
			const models = envConn.baseUrl && envConn.apiKey ? await discoverModels(envConn).catch(() => []) : [];
			registerSub2APIProvider(envConn, models);
			if (removed) {
				ctx.ui.notify("Removed saved Sub2API credentials.", "info");
			} else {
				ctx.ui.notify("No saved Sub2API credentials file found.", "info");
			}
		},
	});

	// Convenience /effort alias for Pi's built-in /thinking command, restricted strictly
	// to the active model's real supported thinking levels.
	pi.registerCommand("effort", {
		description: "Set thinking effort level for the current model (alias for /thinking)",
		getArgumentCompletions: (prefix) => {
			const normalized = prefix.trim().toLowerCase();
			return ALL_THINKING_LEVELS.filter((lvl) => lvl.startsWith(normalized)).map((lvl) => ({
				value: lvl,
				label: lvl,
			}));
		},
		handler: async (args, ctx) => {
			const supported = ctx.model ? getSupportedThinkingLevels(ctx.model) : [...ALL_THINKING_LEVELS];
			const current = pi.getThinkingLevel();
			const raw = args.trim().toLowerCase();

			if (!raw) {
				if (!ctx.hasUI) {
					ctx.ui.notify(
						`Current effort: ${current} (supported for ${ctx.model?.id ?? "model"}: ${supported.join(", ")})`,
						"info",
					);
					return;
				}
				const labels = supported.map((lvl) => (lvl === current ? `${lvl} (current)` : lvl));
				const choice = await ctx.ui.select(
					`Thinking effort for ${ctx.model?.id ?? "current model"}`,
					labels,
				);
				if (!choice) return;
				const chosen = choice.replace(/\s*\(current\)$/, "") as ModelThinkingLevel;
				pi.setThinkingLevel(chosen);
				ctx.ui.notify(`Thinking effort set to ${chosen}`, "info");
				return;
			}

			const normalized = raw === "none" ? "off" : raw;
			if (!supported.includes(normalized as ModelThinkingLevel)) {
				ctx.ui.notify(
					`Unsupported effort "${raw}" for ${ctx.model?.id ?? "current model"}. Supported: ${supported.join(", ")}`,
					"warning",
				);
				return;
			}
			pi.setThinkingLevel(normalized as ModelThinkingLevel);
			ctx.ui.notify(`Thinking effort set to ${normalized}`, "info");
		},
	});
}
