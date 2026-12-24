"use client";

import { useEffect, useState } from "react";

/** {loading} -> {data} or {failed}. */
export function useApi(url) {
  const [state, setState] = useState({ loading: true });
  useEffect(() => {
    let live = true;
    fetch(url)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((data) => live && setState({ data }))
      .catch(() => live && setState({ failed: true }));
    return () => { live = false; };
  }, [url]);
  return state;
}
