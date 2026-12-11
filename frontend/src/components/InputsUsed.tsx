import React from "react";

export interface InputUsedItem {
  label: string;
  value: string;
  unit?: string;
}

/** Echo of the exact values sent to the model, so the result can be checked by hand. */
export const InputsUsed: React.FC<{ items: InputUsedItem[] }> = ({ items }) => (
  <div className="rounded-md border border-border bg-surface-2/60 p-3.5">
    <h3 className="text-xs font-semibold text-text mb-2">Inputs used</h3>
    <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1.5 text-xs">
      {items.map((item) => (
        <div key={item.label} className="flex items-baseline justify-between gap-3 min-w-0">
          <dt className="text-muted truncate">{item.label}</dt>
          <dd className="font-medium text-text tabular-nums text-right break-all">
            {item.value}
            {item.unit ? <span className="text-muted font-normal"> {item.unit}</span> : null}
          </dd>
        </div>
      ))}
    </dl>
  </div>
);
