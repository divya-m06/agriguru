import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { ModelKey } from "../api/types";

/** Health of one model. `loaded` is undefined while unknown (loading or backend down). */
export function useModelStatus(key: ModelKey) {
  const { data } = useQuery({ queryKey: ["health"], queryFn: api.getHealth, refetchInterval: 30_000 });
  const status = data?.models[key];
  return { loaded: status?.loaded, error: status?.error ?? null, runMode: status?.run_mode };
}
