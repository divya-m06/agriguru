import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { ApiError, YieldPredictRequest, YieldPredictResponse } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Select } from "../components/Select";
import { Combobox } from "../components/Combobox";
import { Banner } from "../components/Banner";
import { Disclosure } from "../components/Disclosure";
import { PercentileRangeBar } from "../components/PercentileRangeBar";
import { NumericField } from "../components/NumericField";
import { InputsUsed } from "../components/InputsUsed";
import { FormToolbar, ModelStatusBanner, SubmitButton } from "../components/ModelStatus";
import { useToast } from "../components/Toast";
import { FieldDefs, useNumericForm } from "../lib/useNumericForm";
import { useModelStatus } from "../lib/useModelStatus";
import { useCountUp } from "../lib/useCountUp";

type YieldField = "year" | "rainfall_mm" | "pesticides_tonnes" | "temperature_c";

const FIELDS: FieldDefs<YieldField> = {
  year: { label: "Year", integer: true },
  rainfall_mm: { label: "Average annual rainfall", unit: "mm/year" },
  pesticides_tonnes: { label: "Pesticides used (national total)", unit: "tonnes" },
  temperature_c: { label: "Average temperature", unit: "°C" },
};

// A row of yield_df.csv: India, Maize, 2010 (recorded yield 25,401 hg/ha = 2.54 t/ha).
const EXAMPLE = {
  crop: "Maize",
  area: "India",
  numbers: { year: "2010", rainfall_mm: "1083", pesticides_tonnes: "40093.69", temperature_c: "26.51" },
};

interface Submission {
  result: YieldPredictResponse;
  texts: Record<YieldField, string>;
  crop: string;
  area: string;
}

const fmtNumber = (x: number, digits: number) =>
  x.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const YieldPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [crop, setCrop] = useState("");
  const [cropError, setCropError] = useState<string | undefined>();
  const [area, setArea] = useState("");
  const [submission, setSubmission] = useState<Submission | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const { loaded } = useModelStatus("yield_prediction");
  const yieldModel = modelsData?.models.find((m) => m.key === "yield_prediction");
  const crops = options?.yield_prediction.crops ?? [];
  const areas = options?.yield_prediction.areas ?? [];
  const cropNames = options?.crop_names ?? {};
  const ranges = options?.yield_prediction.allowed_ranges;
  const years = options?.yield_prediction.year_range;

  const form = useNumericForm(FIELDS, ranges);

  const mutation = useMutation<YieldPredictResponse, ApiError, { payload: YieldPredictRequest; meta: Omit<Submission, "result"> }>({
    mutationFn: ({ payload }) => api.predictYield(payload),
    onMutate: () => setSubmission(null),
    onSuccess: (result, { meta }) => {
      setSubmission({ result, ...meta });
      showSuccess(`Predicted yield: ${result.yield_t_ha} t/ha`);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const animatedYield = useCountUp(submission?.result.yield_t_ha ?? 0, 600, 4);

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (mutation.isPending) return;
    const submitted = form.validateAll();
    const cropMissing = crop ? undefined : "Crop is required.";
    setCropError(cropMissing);
    if (!submitted || cropMissing) return;
    const payload: YieldPredictRequest = { crop, ...submitted.numbers, area: area || null };
    mutation.mutate({ payload, meta: { texts: submitted.texts, crop, area } });
  };

  const onReset = () => {
    form.reset();
    setCrop("");
    setCropError(undefined);
    setArea("");
    mutation.reset();
    setSubmission(null);
  };

  const fillExample = () => {
    setCrop(EXAMPLE.crop);
    setCropError(undefined);
    setArea(EXAMPLE.area);
    form.fill(EXAMPLE.numbers);
  };

  const copyResult = () => {
    if (!submission) return;
    const r = submission.result;
    navigator.clipboard
      .writeText(`Yield forecast: ${r.crop} ${r.year} — ${r.yield_t_ha} t/ha (${r.yield_hg_ha} hg/ha), ${r.variant_label}`)
      .then(() => showSuccess("Result copied to clipboard"))
      .catch(() => undefined);
  };

  const result = submission?.result;

  return (
    <div>
      <PageHeader
        title="Crop yield forecast"
        description="Forecast the national average yield of a crop from rainfall, pesticide use and temperature. Choosing a known country uses the more accurate with-country model."
      />

      {yieldModel && <Disclosure model={yieldModel} className="mb-4" />}
      <ModelStatusBanner modelKey="yield_prediction" className="mb-4" />

      {mutation.isError && (
        <Banner type="error" title="Prediction failed" message={errorMessage(mutation.error)} className="mb-4" />
      )}

      <form onSubmit={onSubmit} noValidate className="space-y-5">
        <FormToolbar title="Crop, place and climate" onExample={fillExample} onReset={onReset} />

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="flex flex-col gap-1.5">
            <label htmlFor="yield-crop" className="text-xs font-medium text-text">
              Crop<span className="text-error ml-0.5" aria-hidden="true">*</span>
            </label>
            <Select
              id="yield-crop"
              value={crop}
              onChange={(e) => {
                setCrop(e.target.value);
                setCropError(undefined);
              }}
              options={crops.map((c) => ({ label: cropNames[c] || c, value: c }))}
              placeholder="Select a crop…"
              hasError={!!cropError}
              aria-invalid={cropError ? true : undefined}
              aria-describedby={cropError ? "yield-crop-error" : undefined}
            />
            {cropError && (
              <span id="yield-crop-error" role="alert" className="text-xs text-error">{cropError}</span>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <span id="yield-area-label" className="text-xs font-medium text-text">
              Country <span className="text-muted font-normal">(optional)</span>
            </span>
            <Combobox
              labelId="yield-area-label"
              options={areas.map((a) => ({ label: a, value: a }))}
              value={area}
              onChange={setArea}
              placeholder="No country (use the no-country model)"
            />
            <span className="text-[11px] text-muted">
              {area ? "With-country model (Variant B)" : "No-country model (Variant A)"}
            </span>
          </div>

          {(Object.keys(FIELDS) as YieldField[]).map((key) => (
            <NumericField
              key={key}
              id={`yield-${key}`}
              label={FIELDS[key].label}
              unit={FIELDS[key].unit}
              integer={FIELDS[key].integer}
              range={ranges?.[key]}
              value={form.values[key]}
              error={form.errors[key]}
              onChange={(raw) => form.setValue(key, raw)}
              onBlur={() => form.blur(key)}
            />
          ))}
        </div>
        {years && (
          <p className="text-[11px] text-muted">
            The data covers {years.training_min}–{years.training_max}. Later years are accepted with a warning, because
            tree models cannot extrapolate trends.
          </p>
        )}

        <SubmitButton pending={mutation.isPending} disabled={loaded === false} label="Predict yield" pendingLabel="Predicting…" />
      </form>

      <section aria-live="polite" className="mt-8">
        {submission && result && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-5">
            {result.warnings.map((warn, i) => (
              <Banner key={i} type="warning" title="Note" message={warn} />
            ))}

            <div className="flex flex-col sm:flex-row items-start sm:items-end justify-between gap-3 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">
                  Predicted yield — {cropNames[result.crop] || result.crop}, {result.year}
                  {result.area ? `, ${result.area}` : ""}
                </span>
                <div className="flex items-baseline gap-2 flex-wrap">
                  <span className="text-4xl font-semibold text-text tabular-nums tracking-tight">{animatedYield}</span>
                  <span className="text-sm font-medium text-muted">t/ha</span>
                </div>
                <div className="text-xs text-muted tabular-nums mt-0.5">
                  = {fmtNumber(result.yield_hg_ha, 2)} hg/ha (1 t/ha = 10,000 hg/ha)
                </div>
              </div>
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-surface-2 border border-border text-text">
                {result.variant_label}
              </span>
            </div>

            {result.prediction_interval_80_t_ha && result.prediction_interval_80_hg_ha && (
              <div className="space-y-1">
                <PercentileRangeBar prediction={result.yield_t_ha} interval={result.prediction_interval_80_t_ha} />
                <p className="text-[11px] text-muted tabular-nums">
                  In hg/ha: {fmtNumber(result.prediction_interval_80_hg_ha[0], 2)} – {fmtNumber(result.prediction_interval_80_hg_ha[1], 2)}
                </p>
              </div>
            )}

            <InputsUsed
              items={[
                { label: "Crop", value: cropNames[submission.crop] || submission.crop },
                { label: "Country", value: submission.area || "none (no-country model)" },
                ...(Object.keys(FIELDS) as YieldField[]).map((key) => ({
                  label: FIELDS[key].label,
                  value: submission.texts[key],
                  unit: FIELDS[key].unit,
                })),
              ]}
            />

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-3 border-t border-border">
              <span className="text-[11px] text-muted">{result.note}</span>
              <button
                type="button"
                onClick={copyResult}
                className="h-8 px-3 rounded-md border border-border bg-surface-2 text-xs font-medium text-muted hover:text-text flex items-center gap-1.5 transition-colors shrink-0 self-end sm:self-auto"
              >
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                Copy
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
