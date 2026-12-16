"""Provider presets. Never take a URL from an untrusted HTTP request."""
import re

PROVIDERS = {
    "DeepSeek": ("https://api.deepseek.com", "https://platform.deepseek.com/api_keys"),
    "OpenAI": ("https://api.openai.com/v1", "https://platform.openai.com/api-keys"),
    "Qwen · Beijing": ("https://{}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", "https://bailian.console.aliyun.com/"),
    "Qwen · Singapore": ("https://{}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1", "https://modelstudio.console.alibabacloud.com/"),
}


def endpoint(provider, workspace=""):
    url = PROVIDERS[provider][0]
    if "{}" in url:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,62}", workspace):
            raise ValueError("Enter the workspace ID from Model Studio, without a URL.")
        url = url.format(workspace)
    return url + "/chat/completions"


def headers(provider, workspace, model, key):
    endpoint(provider, workspace)
    if not re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", model):
        raise ValueError("Enter the exact model ID shown in your provider console.")
    if not re.fullmatch(r"[!-~]{8,512}", key):
        raise ValueError("Enter an API key without spaces.")
    return {"X-IntentBot-Provider": provider.replace(" · ", "-"),
            "X-IntentBot-Workspace": workspace if provider.startswith("Qwen") else "",
            "X-IntentBot-Model": model, "Authorization": "Bearer " + key}
