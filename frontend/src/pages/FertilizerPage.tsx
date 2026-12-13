import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { ApiError, FertilizerPredictRequest, FertilizerPredictResponse } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Select } from "../components/Select";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { ConfidenceRing } from "../components/ConfidenceRing";
import { Disclosure } from "../components/Disclosure";
import { NumericField } from "../components/NumericField";
import { InputsUsed } from "../components/InputsUsed";
import { FormToolbar, ModelStatusBanner, SubmitButton } from "../components/ModelStatus";
import { RangeWarnings } from "../components/RangeWarnings";
import { useToast } from "../components/Toast";
import { FERTILIZER_FIELDS } from "../lib/fields";
import { formatPercent } from "../lib/format";
import { FieldDefs, useNumericForm } from "../lib/useNumericForm";
import { useModelStatus } from "../lib/useModelStatus";

type FertField = keyof typeof FERTILIZER_FIELDS;

const FIELDS: FieldDefs<FertField> = FERTILIZER_FIELDS;

// First row of "Fertilizer Prediction.csv" (labelled "Urea").
const EXAMPLE = {
  soil: "Sandy",
  crop: "Maize",
  numbers: { temperature: "26", humidity: "52", moisture: "38", nitrogen: "37", potassium: "0", phosphorous: "0" },
};

interface Submission {
  result: FertilizerPredictResponse;
  texts: Record<FertField, string>;
}

export const FertilizerPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [soil, setSoil] = useState("");
  const [crop, setCrop] = useState("");
  const [selectErrors, setSelectErrors] = useState<{ soil?: string; crop?: string }>({});
  const [submission, setSubmission] = useState<Submission | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const { loaded } = useModelStatus("fertilizer_recommendation");
  const fertilizerModel = modelsData?.models.find((m) => m.key === "fertilizer_recommendation");
  const fertilizers = options?.fertilizer_recommendation.classes;
  const soilTypes = options?.fertilizer_recommendation.soil_types ?? [];
  const cropTypes = options?.fertilizer_recommendation.crop_types ?? [];
  const cropNames = options?.crop_names ?? {};
  const ranges = options?.fertilizer_recommendation.allowed_ranges;

  const form = useNumericForm(FIELDS, ranges);

  const mutation = useMutation<FertilizerPredictResponse, ApiError, { payload: FertilizerPredictRequest; texts: Record<FertField, string> }>({
    mutationFn: ({ payload }) => api.predictFertilizer(payload),
    onMutate: () => setSubmission(null),
    onSuccess: (result, { texts }) => {
      setSubmission({ result, texts });
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const onSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (mutation.isPending) return;
    const submitted = form.validateAll();
    const errs = {
      soil: soil ? undefined : "Soil type is required.",
      crop: crop ? undefined : "Crop type is required.",
    };
    setSelectErrors(errs);
    if (!submitted || errs.soil || errs.crop) return;
    mutation.mutate({ payload: { ...submitted.numbers, soil_type: soil, crop_type: crop }, texts: submitted.texts });
  };

  const onReset = () => {
    form.reset();
    setSoil("");
    setCrop("");
    setSelectErrors({});
    mutation.reset();
    setSubmission(null);
  };

  const fillExample = () => {
    setSoil(EXAMPLE.soil);
    setCrop(EXAMPLE.crop);
    setSelectErrors({});
    form.fill(EXAMPLE.numbers);
  };

  const copyResult = () => {
    if (!submission) return;
    const r = submission.result;
    navigator.clipboard
      .writeText(`Fertilizer recommendation: ${r.top_fertilizer} (${formatPercent(r.top_confidence)})`)
      .then(() => showSuccess("Result copied to clipboard"))
      .catch(() => undefined);
  };

  const selectField = (
    id: string,
    label: string,
    value: string,
    setValue: (v: string) => void,
    items: string[],
    error: string | undefined,
    clearError: () => void
  ) => (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className="text-xs font-medium text-text">
        {label}<span className="text-error ml-0.5" aria-hidden="true">*</span>
      </label>
      <Select
        id={id}
        value={value}
        onChange={(e) => {
          setValue(e.target.value);
          clearError();
        }}
        options={items.map((v) => ({ value: v, label: cropNames[v] || v }))}
        placeholder={`Select ${label.toLowerCase()}…`}
        hasError={!!error}
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? `${id}-error` : undefined}
      />
      {error && <span id={`${id}-error`} role="alert" className="text-xs text-error">{error}</span>}
    </div>
  );

  return (
    <div>
      <PageHeader
        title="Fertilizer recommendation"
        description={`Enter the nutrient and weather values and choose the soil and crop type. ${fertilizers?.length ? `The model ranks ${fertilizers.length} fertilizers: ${fertilizers.join(", ").replace(/-/g, "\u2011")}.` : ""}`}
      />

      {fertilizerModel && <Disclosure model={fertilizerModel} className="mb-4" />}
      <ModelStatusBanner modelKey="fertilizer_recommendation" className="mb-4" />

      {mutation.isError && (
        <Banner type="error" title="Prediction failed" message={errorMessage(mutation.error)} className="mb-4" />
      )}

      <form onSubmit={onSubmit} noValidate className="space-y-5">
        <FormToolbar title="Soil, crop and nutrients" onExample={fillExample} onReset={onReset} />

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {selectField("fert-soil", "Soil type", soil, setSoil, soilTypes, selectErrors.soil, () =>
            setSelectErrors((p) => ({ ...p, soil: undefined }))
          )}
          {selectField("fert-crop", "Crop type", crop, setCrop, cropTypes, selectErrors.crop, () =>
            setSelectErrors((p) => ({ ...p, crop: undefined }))
          )}
          {(Object.keys(FIELDS) as FertField[]).map((key) => (
            <NumericField
              key={key}
              id={`fert-${key}`}
              label={FIELDS[key].label}
              unit={FIELDS[key].unit}
              range={ranges?.[key]}
              value={form.values[key]}
              error={form.errors[key]}
              onChange={(raw) => form.setValue(key, raw)}
              onBlur={() => form.blur(key)}
            />
          ))}
        </div>

        <SubmitButton pending={mutation.isPending} disabled={loaded === false} label="Recommend fertilizer" pendingLabel="Predicting…" />
      </form>

      <section aria-live="polite" className="mt-8">
        {submission && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-5">
            <RangeWarnings warnings={submission.result.warnings} />
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Recommended fertilizer</span>
                <span className="text-2xl sm:text-3xl font-semibold text-text">{submission.result.top_fertilizer}</span>
              </div>
              <ConfidenceRing percentage={submission.result.top_confidence * 100} label="Model probability" />
            </div>

            <div>
              <div className="text-xs text-muted font-medium mb-3">Top {submission.result.recommendations.length} fertilizers</div>
              <ResultBars
                items={submission.result.recommendations.map((item) => ({
                  label: item.fertilizer,
                  probability: item.probability,
                  percentage: item.confidence_pct,
                }))}
              />
            </div>

            <InputsUsed
              items={[
                { label: "Soil type", value: String(submission.result.inputs.soil_type) },
                { label: "Crop type", value: cropNames[String(submission.result.inputs.crop_type)] || String(submission.result.inputs.crop_type) },
                ...(Object.keys(FIELDS) as FertField[]).map((key) => ({
                  label: FIELDS[key].label,
                  value: submission.texts[key],
                  unit: FIELDS[key].unit,
                })),
              ]}
            />

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-3 border-t border-border">
              <span className="text-[11px] text-muted">{submission.result.note}</span>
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
