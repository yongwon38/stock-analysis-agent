// Kept in this browser only: without a login a server copy could be read and changed by anyone with the address.
const KEY = "portfolio.v1";

export function load(storage) {
  const raw = storage.getItem(KEY);
  if (!raw) return [];
  const items = JSON.parse(raw);
  if (!Array.isArray(items)) throw new Error("unexpected portfolio data");
  return items;
}

export function save(storage, items) {
  storage.setItem(KEY, JSON.stringify(items));
}

const amount = (text) => {
  const t = text.replace(/[,\s]/g, "");
  return t === "" ? null : /^\d+(\.\d+)?$/.test(t) && Number(t) > 0 ? Number(t) : NaN;
};

/** {item} or {error, field}. Quantity and price are optional. */
export function parse(form, items) {
  const name = form.name.trim();
  if (!name) return { field: "name", error: "종목 이름이나 코드를 적어 주세요." };
  if (items.some((i) => i.name.toLowerCase() === name.toLowerCase())) return { field: "name", error: "이미 추가한 종목이에요." };
  const quantity = amount(form.quantity);
  if (Number.isNaN(quantity)) return { field: "quantity", error: "수량은 0보다 큰 숫자로 적어 주세요." };
  const price = amount(form.price);
  if (Number.isNaN(price)) return { field: "price", error: "매수가는 0보다 큰 숫자로 적어 주세요." };
  return { item: { name, quantity, price } };
}

export const cost = (i) => (i.quantity && i.price ? i.quantity * i.price : null);
