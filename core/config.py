"""Default hyper-parameters of the SE-EV framework (see report, 'Proposed Solution')."""

SE_SUSPECT_THRESHOLD = 0.50   # tau_SE : baseline flags hallucination if normalised SE exceeds this
LAMBDA_UNVERIFIED = 0.40      # lambda : penalty for claims that cannot be verified (0..1)
ALPHA = 0.40                  # weight of normalised semantic entropy
BETA = 0.40                   # weight of retrieval-verification score
GAMMA = 0.20                  # weight of rule-based score
TAU_H = 0.35                  # tau_H : combined-score threshold

DEFAULT_MODELS = {"chatgpt": "gpt-4o-mini", "gemini": "gemini-3.5-flash-lite", "kimi": "moonshot-v1-8k",
                  "groq": "llama-3.3-70b-versatile"}   # edit if a provider retires a model
ENV_KEYS = {"chatgpt": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "kimi": "KIMI_API_KEY", "groq": "GROQ_API_KEY"}
GEMINI_FALLBACKS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]  # tried in order on HTTP 404
AUTO_ORDER = [("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY"), ("kimi", "KIMI_API_KEY"), ("openai", "OPENAI_API_KEY")]
