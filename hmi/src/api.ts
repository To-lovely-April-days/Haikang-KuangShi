// 后端 HTTP 接口封装。界面与后端同源（由后端在 /hmi/ 提供），所以地址都用相对路径。

export const API = "/api/v1";

export class ApiError extends Error {
  code: string;
  status: number;
  detail: Record<string, any>;
  constructor(status: number, code: string, message: string, detail: Record<string, any> = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

/** 409 的 detail.reasons → 操作员能看懂的话。 */
export const REASON_TEXT: Record<string, string> = {
  NO_MODEL_DEPLOYED: "还没有调用方案，请先在开始页调用一个已训练的方案",
  CAMERA_DISCONNECTED: "相机不在线",
  MCU_DISCONNECTED: "下位机不在线",
  SAMPLING_IN_PROGRESS: "正在采样，请先停止采集",
  IN_FAULT: "设备处于故障状态，故障消除后再操作",
  ALREADY_RUNNING: "正在运行或已暂停，请先停止",
  NOT_RUNNING: "当前没有在运行",
  NOT_SAMPLING: "当前没有在采样",
  BACKGROUND_NOT_LEARNED: "还没有设置分割背景，请到 图像 › 采集设置 里取背景色或学习背景",
  LOCKED: "设备使用期限已到，输入授权码后才能运行",
};

/** 把接口错误变成一句给操作员看的话。 */
export function errorText(e: unknown): string {
  if (e instanceof ApiError) {
    const reasons: string[] = Array.isArray(e.detail?.reasons) ? e.detail.reasons : [];
    const known = reasons.map((r) => REASON_TEXT[r]).filter(Boolean);
    if (known.length) return known.join("；");
    if (e.code === "PARAM_OUT_OF_RANGE" && Array.isArray(e.detail?.range) && e.detail.range.length === 2) {
      return `${e.message}（允许范围 ${e.detail.range[0]} ~ ${e.detail.range[1]}）`;
    }
    if (e.code === "DEVICE_OFFLINE") return "设备不在线：" + e.message;
    return e.message || `请求失败（${e.status}）`;
  }
  if (e instanceof TypeError) return "连不上后端，请检查网线和算力盒";
  return String((e as any)?.message ?? e);
}

export async function api<T = any>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof Blob) {
    // 文件本身就是请求体（导入模型包）
    (init.headers as Record<string, string>)["Content-Type"] = "application/zip";
    init.body = body;
  } else if (body !== undefined) {
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const r = await fetch(API + path, init);
  let data: any = null;
  const text = await r.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }
  if (!r.ok) {
    const err = data?.error ?? {};
    throw new ApiError(r.status, err.code ?? "HTTP_" + r.status, err.message ?? r.statusText, err.detail ?? {});
  }
  return data as T;
}

export const get = <T = any>(path: string) => api<T>("GET", path);
export const post = <T = any>(path: string, body?: unknown) => api<T>("POST", path, body ?? {});
export const put = <T = any>(path: string, body?: unknown) => api<T>("PUT", path, body ?? {});
export const patch = <T = any>(path: string, body?: unknown) => api<T>("PATCH", path, body ?? {});
export const del = <T = any>(path: string) => api<T>("DELETE", path);
/** 把一个文件作为请求体上传。 */
export const upload = <T = any>(path: string, file: Blob) => api<T>("POST", path, file);

/** WebSocket 地址（同源）。 */
export function wsUrl(path: string): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${API}${path}`;
}

/** 样本编号含 "/"，放进路径前要编码。 */
export const sid = (sampleId: string) => encodeURIComponent(sampleId);
