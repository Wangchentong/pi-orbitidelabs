import fs from "node:fs";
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
const TIERED_API = "sub2api-tiered";
const PREFERRED_DEFAULTS = ["gpt-6.2-sol", "deepseek-v4.1-flash-1017", "claude-opus-5-5", "gemini-4-neon"];
const ALL_LEVELS: readonly ModelThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
const SUFFIX_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;
type SuffixLevel = (typeof SUFFIX_LEVELS)[number];

const TIER_SUFFIX_RE = /^(.+)-(minimal|low|medium|high|xhigh|max)$/i;
const NON_CHAT_RE =
	/^gpt-image-|^codex-auto-review$|-(audio|realtime)-|-tiered$|(embedding|whisper|moderation|tts|stt|imagine|video)/i;
const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

type BuiltinModel = ReturnType<typeof getBuiltinModels>[number];
interface Connection {
	baseUrl: string;
	apiKey: string;
	keyFromEnv: boolean;
}
interface ModelFilter {
	allow?: string[];
	deny?: string[];
}
interface TieredRoute {
	backend: "anthropic" | "google";
	baseUrl: string;
	tiers: Map<SuffixLevel, string>;
	fallbackId?: string;
}
interface CollapsedModel {
	id: string;
	tiers: Map<SuffixLevel, string>;
	hasBareId: boolean;
}

const agentDir = () =>
	process.env.PI_CODING_AGENT_DIR?.trim()
		? path.resolve(process.env.PI_CODING_AGENT_DIR.trim())
		: path.join(os.homedir(), ".pi", "agent");

const configPath = (name: string) => path.join(agentDir(), name);
const normalizeUrl = (raw: string) => raw.trim().replace(/\/+$/, "").replace(/\/v1(?:beta)?$/, "");

function readJson<T>(filePath: string): T | null {
	try {
		return fs.existsSync(filePath) ? (JSON.parse(fs.readFileSync(filePath, "utf8")) as T) : null;
	} catch {
		return null;
	}
}

function writeJson(filePath: string, value: unknown, mode?: number): void {
	fs.mkdirSync(path.dirname(filePath), { recursive: true });
	fs.writeFileSync(filePath, `${JSON.stringify(value, null, 2)}\n`, mode ? { encoding: "utf8", mode } : "utf8");
	if (mode) {
		try {
			fs.chmodSync(filePath, mode);
		} catch {
			// Ignore on platforms without POSIX chmod.
		}
	}
}

function validateUrl(raw: string): string {
	const url = normalizeUrl(raw);
	const parsed = new URL(url);
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		throw new Error(`Unsupported URL protocol "${parsed.protocol}". Use http:// or https://.`);
	}
	return url;
}

function bypassProxyFor(baseUrl: string): void {
	try {
		const host = new URL(baseUrl).hostname;
		if (!host) return;
		const items = (process.env.NO_PROXY || process.env.no_proxy || "")
			.split(",")
			.map((s) => s.trim())
			.filter(Boolean);
		if (!items.some((item) => item.toLowerCase() === host.toLowerCase())) items.push(host);
		process.env.NO_PROXY = process.env.no_proxy = items.join(",");
	} catch {
		// Ignore malformed URLs.
	}
}

function resolveConnection(): Connection {
	const saved = readJson<{ baseUrl?: string; apiKey?: string }>(configPath("sub2api.json")) ?? {};
	const envUrl = process.env.SUB2API_BASE_URL?.trim() ?? "";
	const envKey = process.env.SUB2API_API_KEY?.trim() ?? "";
	const baseUrl = normalizeUrl(envUrl || saved.baseUrl || "");
	if (baseUrl) bypassProxyFor(baseUrl);
	return { baseUrl, apiKey: envKey || saved.apiKey?.trim() || "", keyFromEnv: Boolean(envKey) };
}

function encodeStaticKey(raw: string): string {
	const escaped = raw.replace(/\$/g, "$$$$");
	return escaped.startsWith("!") ? `$${escaped}` : escaped;
}

function loadModelFilter(): ModelFilter | null {
	const pkgDir = path.dirname(fs.realpathSync(fileURLToPath(import.meta.url)));
	const candidates = [
		process.env.PI_SUB2API_MODELS_CONFIG?.trim(),
		configPath("sub2api-models.json"),
		path.resolve(pkgDir, "..", "config", "sub2api-models.json"),
	].filter((p): p is string => Boolean(p));

	for (const candidate of candidates) {
		const parsed = readJson<ModelFilter>(candidate);
		if (parsed && typeof parsed === "object") return parsed;
	}
	return null;
}

const toRegexes = (patterns?: string[]): RegExp[] =>
	(patterns ?? [])
		.map((p) => (typeof p === "string" ? p.trim() : ""))
		.filter(Boolean)
		.map((p) => new RegExp(`^${p.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*")}$`, "i"));

async function fetchModelIds(baseUrl: string, apiKey: string, signal?: AbortSignal): Promise<string[]> {
	if (!baseUrl || !apiKey) return [];
	const timeout = AbortSignal.timeout(FETCH_TIMEOUT_MS);
	const combined = signal && "any" in AbortSignal ? AbortSignal.any([signal, timeout]) : (signal ?? timeout);
	const res = await fetch(`${baseUrl}/v1/models`, {
		headers: { Authorization: `Bearer ${apiKey}`, Accept: "application/json" },
		signal: combined,
	});
	if (!res.ok) throw new Error(`Sub2API /v1/models returned HTTP ${res.status}`);
	const body = (await res.json()) as { data?: Array<{ id?: string }> };
	const ids = (body.data ?? [])
		.map((m) => (typeof m?.id === "string" ? m.id.trim() : ""))
		.filter((id) => id.length > 0 && !NON_CHAT_RE.test(id));
	return [...new Set(ids)];
}

function buildBuiltinIndex(): Map<string, BuiltinModel> {
	const index = new Map<string, BuiltinModel>();
	for (const provider of ["deepseek", "openai", "anthropic", "google"] as const) {
		try {
			for (const model of getBuiltinModels(provider)) {
				if (!index.has(model.id)) index.set(model.id, model);
			}
		} catch {
			// Optional provider catalog absent in custom build.
		}
	}
	return index;
}

function findBuiltinMeta(id: string, index: Map<string, BuiltinModel>): BuiltinModel | undefined {
	const strippedTier = id.replace(/-(minimal|low|medium|high|xhigh|max)$/i, "");
	const strippedDate = id.replace(/-\d{4}-\d{2}-\d{2}$/, "").replace(/-chat-latest$/, "");
	return (
		index.get(id) ??
		index.get(strippedTier) ??
		index.get(`${strippedTier}-preview`) ??
		index.get(strippedDate) ??
		(id.startsWith("deepseek-") ? index.get("deepseek-flash") : undefined) ??
		(id === "gemini-3-flash" ? index.get("gemini-3-flash-preview") : undefined)
	);
}

function collapseAndFilter(rawIds: string[], filter: ModelFilter | null): CollapsedModel[] {
	const deny = toRegexes(filter?.deny);
	const allow = toRegexes(filter?.allow);
	const byBase = new Map<string, CollapsedModel>();

	for (const rawId of rawIds) {
		if (deny.some((re) => re.test(rawId))) continue;
		const m = TIER_SUFFIX_RE.exec(rawId);
		const baseId = m ? m[1] : rawId;
		let entry = byBase.get(baseId);
		if (!entry) {
			entry = { id: baseId, tiers: new Map(), hasBareId: false };
			byBase.set(baseId, entry);
		}
		if (m) entry.tiers.set(m[2].toLowerCase() as SuffixLevel, rawId);
		else entry.hasBareId = true;
	}

	const visible = [...byBase.values()].filter((e) => !deny.some((re) => re.test(e.id)));
	if (allow.length === 0) return visible;

	const ordered: CollapsedModel[] = [];
	const seen = new Set<string>();
	for (const re of allow) {
		for (const entry of visible) {
			if (!seen.has(entry.id) && re.test(entry.id)) {
				seen.add(entry.id);
				ordered.push(entry);
			}
		}
	}
	return ordered;
}

function strictTierMap(tiers: Map<SuffixLevel, string>): ThinkingLevelMap {
	const map: ThinkingLevelMap = { off: null, minimal: null, low: null, medium: null, high: null, xhigh: null, max: null };
	for (const lvl of SUFFIX_LEVELS) if (tiers.has(lvl)) map[lvl] = lvl;
	return map;
}

function toProviderModel(
	entry: CollapsedModel,
	baseUrl: string,
	builtins: Map<string, BuiltinModel>,
	routes: Map<string, TieredRoute>,
): ProviderModelConfig {
	const { id, tiers, hasBareId } = entry;
	const meta = findBuiltinMeta(id, builtins);
	const common = {
		type: "chat" as const,
		id,
		input: meta?.input ?? (["text", "image"] as ("text" | "image")[]),
		inputLimits: meta?.inputLimits,
	};

	if (id.startsWith("deepseek-")) {
		return {
			...common,
			name: id === "deepseek-v4.1-flash-1017" || id === "deepseek-flash" ? "DeepSeek V4.1 Flash (Sub2API)" : `${id} (Sub2API)`,
			api: "openai-completions",
			baseUrl: `${baseUrl}/v1`,
			reasoning: true,
			thinkingLevelMap: { off: "none", minimal: null, low: "low", medium: null, high: "high", xhigh: "xhigh", max: "max" },
			cost: ZERO_COST,
			contextWindow: meta?.contextWindow ?? 1_000_000,
			maxTokens: meta?.maxTokens ?? 384_000,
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

	const isClaude = id.startsWith("claude-") || id.startsWith("gpt-oss-");
	const isGemini = id.startsWith("gemini-");
	if (isClaude || isGemini) {
		const routeUrl = isGemini ? `${baseUrl}/v1beta` : baseUrl;
		const isTiered = tiers.size > 0;
		if (isTiered) {
			routes.set(id, {
				backend: isGemini ? "google" : "anthropic",
				baseUrl: routeUrl,
				tiers,
				fallbackId: hasBareId ? id : undefined,
			});
		}
		return {
			...common,
			name: `${id} (Sub2API)`,
			api: isTiered ? TIERED_API : isGemini ? "google-generative-ai" : "anthropic-messages",
			baseUrl: routeUrl,
			reasoning: isTiered ? true : (meta?.reasoning ?? true),
			thinkingLevelMap: isTiered ? strictTierMap(tiers) : meta?.thinkingLevelMap,
			cost: meta?.cost ?? ZERO_COST,
			contextWindow: meta?.contextWindow ?? (isGemini ? 1_048_576 : 1_000_000),
			maxTokens: meta?.maxTokens ?? (isGemini ? 65_536 : 128_000),
		};
	}

	return {
		...common,
		name: `${id} (Sub2API)`,
		api: "openai-responses",
		baseUrl: `${baseUrl}/v1`,
		reasoning: meta?.reasoning ?? true,
		thinkingLevelMap: meta?.thinkingLevelMap,
		cost: meta?.cost ?? ZERO_COST,
		contextWindow: meta?.contextWindow ?? 400_000,
		maxTokens: meta?.maxTokens ?? 128_000,
	};
}

function patchEventModel(event: AssistantMessageEvent, id: string, api: Api): AssistantMessageEvent {
	const patch = (msg: AssistantMessage): AssistantMessage => ({ ...msg, model: id, api });
	if ("partial" in event && event.partial) return { ...event, partial: patch(event.partial) };
	if (event.type === "done") return { ...event, message: patch(event.message) };
	if (event.type === "error") return { ...event, error: patch(event.error) };
	return event;
}

export default async function (pi: ExtensionAPI) {
	const builtins = buildBuiltinIndex();
	let routes = new Map<string, TieredRoute>();
	let activeConn = resolveConnection();

	const discoverModels = async (conn = resolveConnection(), signal?: AbortSignal): Promise<ProviderModelConfig[]> => {
		activeConn = conn;
		if (!conn.baseUrl || !conn.apiKey) {
			routes = new Map();
			return [];
		}
		const collapsed = collapseAndFilter(await fetchModelIds(conn.baseUrl, conn.apiKey, signal), loadModelFilter());
		const nextRoutes = new Map<string, TieredRoute>();
		const models = collapsed.map((e) => toProviderModel(e, conn.baseUrl, builtins, nextRoutes));
		routes = nextRoutes;
		return models;
	};

	const streamTiered = (
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): AssistantMessageEventStream => {
		const out = createAssistantMessageEventStream();
		(async () => {
			try {
				const route = routes.get(model.id);
				if (!route) throw new Error(`Sub2API route missing for ${model.id}. Run /sub2api-login or /model to refresh.`);

				const clamped = clampThinkingLevel(model, options?.reasoning ?? "medium");
				const tier = clamped !== "off" ? (clamped as SuffixLevel) : undefined;
				const upstreamId = (tier && route.tiers.get(tier)) ?? route.fallbackId ?? route.tiers.values().next().value;
				if (!upstreamId) throw new Error(`No upstream Sub2API tier for ${model.id}`);

				const mappedContext: TranscriptContext = {
					...context,
					messages: context.messages.map((msg) =>
						msg.role === "assistant" && msg.provider === model.provider && msg.api === model.api && msg.model === model.id
							? { ...msg, model: upstreamId }
							: msg,
					),
				};
				const target = { ...model, id: upstreamId, baseUrl: route.baseUrl };
				const opts: SimpleStreamOptions = {
					...options,
					apiKey: options?.apiKey || activeConn.apiKey,
					reasoning: tier as ThinkingLevel | undefined,
				};
				const inner =
					route.backend === "anthropic"
						? anthropicMessagesApi().streamSimple(target as unknown as Model<"anthropic-messages">, mappedContext, opts)
						: googleGenerativeAIApi().streamSimple(target as unknown as Model<"google-generative-ai">, mappedContext, opts);

				for await (const event of inner) out.push(patchEventModel(event, model.id, model.api));
			} catch (error) {
				out.push({
					type: "error",
					reason: "error",
					error: {
						role: "assistant",
						content: [],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { ...ZERO_COST, total: 0 } },
						stopReason: "error",
						errorMessage: error instanceof Error ? error.message : String(error),
						timestamp: Date.now(),
					},
				});
			} finally {
				out.end();
			}
		})();
		return out;
	};

	const registerProvider = (conn: Connection, models: ProviderModelConfig[]) => {
		pi.registerProvider("sub2api", {
			name: "Sub2API",
			baseUrl: `${conn.baseUrl || "http://127.0.0.1:8080"}/v1`,
			apiKey: conn.keyFromEnv ? "${SUB2API_API_KEY}" : conn.apiKey ? encodeStaticKey(conn.apiKey) : "${SUB2API_API_KEY}",
			api: TIERED_API,
			models,
			streamSimple: streamTiered,
			refreshModels: (ctx) => discoverModels(resolveConnection(), ctx.signal),
		});
	};

	registerProvider(activeConn, await discoverModels(activeConn).catch(() => []));

	pi.on("session_start", (_event, ctx) => {
		const conn = resolveConnection();
		if (!conn.baseUrl || !conn.apiKey) {
			ctx.ui.notify("Sub2API not configured yet. Run /sub2api-login to enter your gateway URL and API key.", "info");
		}
	});

	pi.registerCommand("sub2api-login", {
		description: "Configure Sub2API gateway URL and API key (saved locally with 0600 permissions)",
		handler: async (args, ctx) => {
			const [argUrl, argKey] = args.trim().split(/\s+/).filter(Boolean);
			const saved = readJson<{ baseUrl?: string }>(configPath("sub2api.json")) ?? {};
			const ask = async (given: string | undefined, title: string, placeholder: string): Promise<string | null> => {
				if (given) return given;
				if (!ctx.hasUI) {
					ctx.ui.notify("Usage: /sub2api-login <sub2api-base-url> <api-key>", "warning");
					return null;
				}
				const entered = (await ctx.ui.input(title, placeholder))?.trim();
				if (!entered) {
					ctx.ui.notify("Sub2API login cancelled.", "info");
					return null;
				}
				return entered;
			};

			const rawUrl = await ask(
				argUrl,
				"Sub2API Base URL (e.g. http://gateway-host:18080)",
				process.env.SUB2API_BASE_URL?.trim() || saved.baseUrl || "http://",
			);
			if (!rawUrl) return;

			let baseUrl: string;
			try {
				baseUrl = validateUrl(rawUrl);
			} catch (err) {
				ctx.ui.notify(err instanceof Error ? err.message : String(err), "error");
				return;
			}

			const apiKey = await ask(argKey, "Sub2API API Key (from your lab admin)", "sk-...");
			if (!apiKey) return;

			bypassProxyFor(baseUrl);
			const nextConn: Connection = { baseUrl, apiKey, keyFromEnv: false };
			let models: ProviderModelConfig[];
			try {
				models = await discoverModels(nextConn);
			} catch (err) {
				ctx.ui.notify(`Failed to connect to ${baseUrl}: ${err instanceof Error ? err.message : String(err)}`, "error");
				return;
			}
			if (models.length === 0) {
				ctx.ui.notify(`Connected to ${baseUrl}, but no chat models matched the active filter.`, "warning");
				return;
			}

			const savedPath = configPath("sub2api.json");
			writeJson(savedPath, { baseUrl, apiKey }, 0o600);

			const defaultModel = PREFERRED_DEFAULTS.find((id) => models.some((m) => m.id === id)) ?? models[0]?.id;
			const settings = readJson<Record<string, unknown>>(configPath("settings.json")) ?? {};
			writeJson(configPath("settings.json"), { ...settings, defaultProvider: "sub2api", ...(defaultModel ? { defaultModel } : {}) });

			registerProvider(nextConn, models);
			if (defaultModel) {
				const target = ctx.modelRegistry.find("sub2api", defaultModel);
				if (target) await pi.setModel(target);
			}
			ctx.ui.notify(`Sub2API configured (${models.length} models loaded, saved to ${savedPath}). Use /model to switch.`, "info");
		},
	});

	pi.registerCommand("sub2api-logout", {
		description: "Remove saved local Sub2API URL and API key (~/.pi/agent/sub2api.json)",
		handler: async (_args, ctx) => {
			const file = configPath("sub2api.json");
			const removed = fs.existsSync(file);
			if (removed) fs.unlinkSync(file);
			const envConn = resolveConnection();
			registerProvider(envConn, await discoverModels(envConn).catch(() => []));
			ctx.ui.notify(removed ? "Removed saved Sub2API credentials." : "No saved Sub2API credentials file found.", "info");
		},
	});

	pi.registerCommand("effort", {
		description: "Set thinking effort level for the current model (alias for /thinking)",
		getArgumentCompletions: (prefix) =>
			ALL_LEVELS.filter((l) => l.startsWith(prefix.trim().toLowerCase())).map((l) => ({ value: l, label: l })),
		handler: async (args, ctx) => {
			const supported = ctx.model ? getSupportedThinkingLevels(ctx.model) : [...ALL_LEVELS];
			const current = pi.getThinkingLevel();
			const raw = args.trim().toLowerCase();

			let chosen: ModelThinkingLevel | undefined;
			if (!raw) {
				if (!ctx.hasUI) {
					ctx.ui.notify(`Current effort: ${current} (supported: ${supported.join(", ")})`, "info");
					return;
				}
				const pick = await ctx.ui.select(
					`Thinking effort for ${ctx.model?.id ?? "current model"}`,
					supported.map((l) => (l === current ? `${l} (current)` : l)),
				);
				if (!pick) return;
				chosen = pick.replace(/\s*\(current\)$/, "") as ModelThinkingLevel;
			} else {
				const normalized = (raw === "none" ? "off" : raw) as ModelThinkingLevel;
				if (!supported.includes(normalized)) {
					ctx.ui.notify(`Unsupported effort "${raw}" for ${ctx.model?.id ?? "model"}. Supported: ${supported.join(", ")}`, "warning");
					return;
				}
				chosen = normalized;
			}

			pi.setThinkingLevel(chosen);
			ctx.ui.notify(`Thinking effort set to ${chosen}`, "info");
		},
	});
}
