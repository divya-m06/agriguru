import React, { useState } from "react";
import { useForm, Controller } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import * as z from "zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { CropPredictRequest, CropPredictResponse, ApiError } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Slider } from "../components/Slider";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { Disclosure } from "../components/Disclosure";
import { ConfidenceRing } from "../components/ConfidenceRing";
import { useToast } from "../components/Toast";

const cropSchema = z.object({
  N: z.number().min(0, "Must be ≥ 0").max(200, "Must be ≤ 200"),
  P: z.number().min(0, "Must be ≥ 0").max(200, "Must be ≤ 200"),
  K: z.number().min(0, "Must be ≥ 0").max(250, "Must be ≤ 250"),
  temperature: z.number().min(0, "Must be ≥ 0").max(55, "Must be ≤ 55"),
  humidity: z.number().min(0, "Must be ≥ 0").max(100, "Must be ≤ 100"),
  ph: z.number().min(1, "Must be ≥ 1").max(14, "Must be ≤ 14"),
  rainfall: z.number().min(0, "Must be ≥ 0").max(500, "Must be ≤ 500"),
});

type CropFormData = z.infer<typeof cropSchema>;

const DEFAULT_VALUES: CropFormData = {
  N: 90,
  P: 42,
  K: 43,
  temperature: 20.8,
  humidity: 82.0,
  ph: 6.5,
  rainfall: 202.9,
};

export const CropPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [result, setResult] = useState<CropPredictResponse | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });

  const cropModel = modelsData?.models.find((m) => m.key === "crop_recommendation");
  const cropNames = options?.crop_names || {};

  const { control, handleSubmit, reset, setValue, formState: { errors } } = useForm<CropFormData>({
    resolver: zodResolver(cropSchema),
    defaultValues: DEFAULT_VALUES,
  });

  const mutation = useMutation<CropPredictResponse, ApiError, CropPredictRequest>({
    mutationFn: api.predictCrop,
    onSuccess: (data) => {
      setResult(data);
      showSuccess(`Recommended crop: ${cropNames[data.top_crop] || data.top_crop}`);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const fillExample = () => {
    setValue("N", 90);
    setValue("P", 42);
    setValue("K", 43);
    setValue("temperature", 20.8);
    setValue("humidity", 82.0);
    setValue("ph", 6.5);
    setValue("rainfall", 202.9);
  };

  const copyResult = () => {
    if (!result) return;
    const cropName = cropNames[result.top_crop] || result.top_crop;
    const text = `Crop Recommendation: ${cropName} (${(result.top_probability * 100).toFixed(1)}% confidence)`;
    navigator.clipboard.writeText(text);
    showSuccess("Prediction copied to clipboard");
  };

  return (
    <div>
      <PageHeader
        title="Crop recommendation"
        description="Recommend optimal agricultural crops from soil nutrient ratios, temperature, humidity, pH, and precipitation."
      />

      {cropModel && <Disclosure model={cropModel} className="mb-6" />}

      {mutation.isError && (
        <Banner
          type="error"
          title="Prediction Failed"
          message={mutation.error?.error?.message || "An unexpected error occurred."}
          className="mb-6"
        />
      )}

      {/* Form with Sliders */}
      <form onSubmit={handleSubmit((v) => mutation.mutate(v))} className="space-y-5">
        <div className="flex items-center justify-between pb-1 border-b border-border/60">
          <span className="text-xs font-semibold text-muted uppercase tracking-wider">
            Soil & Climate Parameters
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={fillExample}
              className="text-xs text-accent hover:text-accent-strong font-medium transition-colors"
            >
              Fill example
            </button>
            <span className="text-border">•</span>
            <button
              type="button"
              onClick={() => reset(DEFAULT_VALUES)}
              className="text-xs text-muted hover:text-text transition-colors"
            >
              Reset
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <Controller
            name="N"
            control={control}
            render={({ field }) => (
              <Slider label="Nitrogen (N)" value={field.value} onChange={field.onChange} min={0} max={140} unit="ratio" error={errors.N?.message} required />
            )}
          />
          <Controller
            name="P"
            control={control}
            render={({ field }) => (
              <Slider label="Phosphorus (P)" value={field.value} onChange={field.onChange} min={5} max={145} unit="ratio" error={errors.P?.message} required />
            )}
          />
          <Controller
            name="K"
            control={control}
            render={({ field }) => (
              <Slider label="Potassium (K)" value={field.value} onChange={field.onChange} min={5} max={205} unit="ratio" error={errors.K?.message} required />
            )}
          />
          <Controller
            name="temperature"
            control={control}
            render={({ field }) => (
              <Slider label="Temperature" value={field.value} onChange={field.onChange} min={8} max={45} step={0.1} unit="°C" error={errors.temperature?.message} required />
            )}
          />
          <Controller
            name="humidity"
            control={control}
            render={({ field }) => (
              <Slider label="Relative Humidity" value={field.value} onChange={field.onChange} min={14} max={100} unit="%" error={errors.humidity?.message} required />
            )}
          />
          <Controller
            name="ph"
            control={control}
            render={({ field }) => (
              <Slider label="Soil pH" value={field.value} onChange={field.onChange} min={3.5} max={9.9} step={0.1} unit="pH" error={errors.ph?.message} required />
            )}
          />
          <div className="sm:col-span-2">
            <Controller
              name="rainfall"
              control={control}
              render={({ field }) => (
                <Slider label="Rainfall" value={field.value} onChange={field.onChange} min={20} max={300} step={0.1} unit="mm" error={errors.rainfall?.message} required />
              )}
            />
          </div>
        </div>

        <div className="pt-2">
          <button
            type="submit"
            disabled={mutation.isPending}
            className="h-9 px-5 rounded-md bg-accent text-on-accent font-semibold text-xs hover:bg-accent-strong transition-colors flex items-center justify-center gap-2 focus:outline-none focus:ring-2 focus:ring-accent disabled:opacity-50 min-h-[40px] sm:min-h-[36px] w-full sm:w-auto shadow-sm"
          >
            {mutation.isPending ? (
              <>
                <span className="h-3 w-3 border-2 border-on-accent/30 border-t-on-accent rounded-full animate-spin" />
                <span>Evaluating...</span>
              </>
            ) : (
              "Predict recommended crop"
            )}
          </button>
        </div>
      </form>

      {/* Results Section */}
      <section aria-live="polite" className="mt-8">
        {result && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-border pb-4 mb-5">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Top Recommendation</span>
                <div className="flex items-center gap-3">
                  <span className="text-2xl sm:text-3xl font-semibold text-text capitalize">
                    {cropNames[result.top_crop] || result.top_crop}
                  </span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-accent-deep text-accent border border-accent/30">
                    Optimal Fit
                  </span>
                </div>
              </div>

              <ConfidenceRing percentage={result.top_probability * 100} label="Model Confidence" />
            </div>

            <div className="mb-5">
              <div className="text-xs text-muted font-medium mb-3">Top 3 Probability Distribution</div>
              <ResultBars
                items={result.recommendations.map((item) => ({
                  label: cropNames[item.crop] || item.crop,
                  probability: item.probability,
                  percentage: item.percentage,
                }))}
              />
            </div>

            <div className="flex items-center justify-end gap-2 pt-3 border-t border-border">
              <button
                type="button"
                onClick={copyResult}
                className="h-8 px-3 rounded-md border border-border bg-surface-2 text-xs font-medium text-muted hover:text-text flex items-center gap-1.5 transition-colors"
              >
                <Copy className="h-3.5 w-3.5" />
                Copy result
              </button>
              <button
                type="button"
                onClick={() => mutation.mutate(DEFAULT_VALUES)}
                className="h-8 px-3 rounded-md border border-border bg-surface-2 text-xs font-medium text-muted hover:text-text flex items-center gap-1.5 transition-colors"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Run again
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
