// 全局交互：提示条、确认框、屏幕数字键盘。任何页面直接调用这里的函数。
import { reactive } from "vue";
import { errorText } from "./api";

export const ui = reactive({
  toasts: [] as { id: number; kind: "ok" | "bad" | "warn"; text: string }[],
  confirm: null as null | { title: string; text: string; okText: string; danger: boolean; resolve: (v: boolean) => void },
  keypad: null as null | {
    title: string;
    value: string;
    min: number;
    max: number;
    decimal: boolean;
    resolve: (v: number | null) => void;
  },
});

let seq = 0;
export function toast(text: string, kind: "ok" | "bad" | "warn" = "ok", ms = 3500) {
  const id = ++seq;
  ui.toasts.push({ id, kind, text });
  setTimeout(() => {
    const i = ui.toasts.findIndex((t) => t.id === id);
    if (i >= 0) ui.toasts.splice(i, 1);
  }, ms);
}
export const toastError = (e: unknown) => toast(errorText(e), "bad", 6000);
export const toastWarnings = (ws?: string[]) => (ws ?? []).forEach((w) => toast(w, "warn", 6000));

/** 弹确认框；所有会改数据的按钮都先确认（原始需求）。 */
export function confirm(title: string, text = "", opts: { okText?: string; danger?: boolean } = {}): Promise<boolean> {
  return new Promise((resolve) => {
    ui.confirm = { title, text, okText: opts.okText ?? "确定", danger: !!opts.danger, resolve };
  });
}

/** 弹屏幕数字键盘；取消返回 null。范围外的数不让确认。 */
export function askNumber(title: string, value: number, min: number, max: number, decimal = false): Promise<number | null> {
  return new Promise((resolve) => {
    ui.keypad = { title, value: String(value ?? ""), min, max, decimal, resolve };
  });
}

/** 执行一个接口动作并统一处理错误；成功返回结果，失败返回 undefined。 */
export async function run<T>(fn: () => Promise<T>, okText?: string): Promise<T | undefined> {
  try {
    const r = await fn();
    if (okText) toast(okText);
    return r;
  } catch (e) {
    toastError(e);
    return undefined;
  }
}
