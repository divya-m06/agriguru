import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { ApiError, CropPredictRequest, CropPredictResponse } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { Disclosure } from "../components/Disclosure";
import { ConfidenceRing } from "../components/ConfidenceRing";
import { NumericField } from "../components/NumericField";
import { InputsUsed } from "../components/InputsUsed";
import { FormToolbar, ModelStatusBanner, SubmitButton } from "../components/ModelStatus";
import { RangeWarnings } from "../components/RangeWarnings";
import { useToast } from "../components/Toast";
import { CROP_FIELDS } from "../lib/fields";
import { formatPercent } from "../lib/format";
import { FieldDefs, useNumericForm } from "../lib/useNumericForm";
import { useModelStatus } from "../lib/useModelStatus";

type CropField = keyof CropPredictRequest;

const FIELDS: FieldDefs<CropField> = CROP_FIELDS;

// First row of Crop_recommendation.csv (labelled "rice"), climate values rounded to 2 decimals.
const EXAMPLE: Record<CropField, string> = {
  N: "90", P: "42", K: "43", temperature: "20.88", humidity: "82", ph: "6.5", rainfall: "202.94",
};

interface Submission {
  result: CropPredictResponse;
  texts: Record<CropField, string>;
}

export const CropPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [submission, setSubmission] = useState<Submission | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const { loaded } = useModelStatus("crop_recommendation");
  const cropModel = modelsData?.models.find((m) => m.key === "crop_recommendation");
  const ranges = options?.crop_recommendation.allowed_ranges;

  const form = useNumericForm(FIELDS, ranges);

  const mutation = useMutation<CropPredictResponse, ApiError, { payload: CropPredictRequest; texts: Record<CropField, string> }>({
    mutationFn: ({ payload }) => api.predictCrop(payload),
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
    if (!submitted) return;
    mutation.mutate({ payload: submitted.numbers, texts: submitted.texts });
  };

  const onReset = () => {
    form.reset();
    mutation.reset();
    setSubmission(null);
  };

  const copyResult = () => {
    if (!submission) return;
    const { result } = submission;
    navigator.clipboard
      .writeText(`Crop recommendation: ${result.top_crop_display_name} (${formatPercent(result.top_probability)})`)
      .then(() => showSuccess("Result copied to clipboard"))
      .catch(() => undefined);
  };

  return (
    <div>
      <PageHeader
        title="Crop recommendation"
        description="Enter the soil nutrients and climate. The model ranks the crops that fit these values best."
      />

      {cropModel && <Disclosure model={cropModel} className="mb-4" />}
      <ModelStatusBanner modelKey="crop_recommendation" className="mb-4" />

      {mutation.isError && (
        <Banner type="error" title="Prediction failed" message={errorMessage(mutation.error)} className="mb-4" />
      )}

      <form onSubmit={onSubmit} noValidate className="space-y-5">
        <FormToolbar title="Soil and climate" onExample={() => form.fill(EXAMPLE)} onReset={onReset} />

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          {(Object.keys(FIELDS) as CropField[]).map((key) => (
            <NumericField
              key={key}
              id={`crop-${key}`}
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

        <SubmitButton
          pending={mutation.isPending}
          disabled={loaded === false}
          label="Recommend crop"
          pendingLabel="Predicting…"
        />
      </form>

      <section aria-live="polite" className="mt-8">
        {submission && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-5">
            <RangeWarnings warnings={submission.result.warnings} />
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Top recommendation</span>
                <span className="text-2xl sm:text-3xl font-semibold text-text">
                  {submission.result.top_crop_display_name}
                </span>
              </div>
              <ConfidenceRing percentage={submission.result.top_probability * 100} label="Model probability" />
            </div>

            <div>
              <div className="text-xs text-muted font-medium mb-3">Top {submission.result.recommendations.length} crops</div>
              <ResultBars
                items={submission.result.recommendations.map((item) => ({
                  label: item.display_name,
                  probability: item.probability,
                  percentage: item.percentage,
                }))}
              />
            </div>

            <InputsUsed
              items={(Object.keys(FIELDS) as CropField[]).map((key) => ({
                label: FIELDS[key].label,
                value: submission.texts[key],
                unit: FIELDS[key].unit,
              }))}
            />

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-3 border-t border-border">
              <span className="text-[11px] text-muted">{cropModel?.limitations}</span>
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
