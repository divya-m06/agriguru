import React, { useState } from "react";
import { useForm, Controller } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import * as z from "zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { YieldPredictRequest, YieldPredictResponse, ApiError } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Slider } from "../components/Slider";
import { Select } from "../components/Select";
import { Combobox } from "../components/Combobox";
import { Banner } from "../components/Banner";
import { Disclosure } from "../components/Disclosure";
import { PercentileRangeBar } from "../components/PercentileRangeBar";
import { useCountUp } from "../lib/useCountUp";
import { useToast } from "../components/Toast";

const yieldSchema = z.object({
  crop: z.string().min(1, "Please select a crop"),
  year: z.number().int().min(1960).max(2050),
  rainfall_mm: z.number().min(0).max(6000),
  pesticides_tonnes: z.number().min(0).max(500000),
  temperature_c: z.number().min(-20).max(60),
  area: z.string().optional(),
});

type YieldFormData = z.infer<typeof yieldSchema>;

const DEFAULT_VALUES: YieldFormData = {
  crop: "Maize",
  year: 2013,
  rainfall_mm: 1485.0,
  pesticides_tonnes: 121.0,
  temperature_c: 16.37,
  area: "India",
};

export const YieldPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [result, setResult] = useState<YieldPredictResponse | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });

  const yieldModel = modelsData?.models.find((m) => m.key === "yield_prediction");
  const crops = options?.yield_prediction?.crops || [];
  const areas = options?.yield_prediction?.areas || [];

  const { control, handleSubmit, reset, setValue } = useForm<YieldFormData>({
    resolver: zodResolver(yieldSchema),
    defaultValues: DEFAULT_VALUES,
  });

  const mutation = useMutation<YieldPredictResponse, ApiError, YieldFormData>({
    mutationFn: (values) => {
      const payload: YieldPredictRequest = {
        crop: values.crop,
        year: values.year,
        rainfall_mm: values.rainfall_mm,
        pesticides_tonnes: values.pesticides_tonnes,
        temperature_c: values.temperature_c,
      };
      if (values.area?.trim()) payload.area = values.area.trim();
      return api.predictYield(payload);
    },
    onSuccess: (data) => {
      setResult(data);
      showSuccess(`Predicted harvest yield: ${data.yield_t_ha.toFixed(2)} t/ha`);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const animatedYield = useCountUp(result?.yield_t_ha ?? 0, 600, 2);

  const copyResult = () => {
    if (!result) return;
    const text = `Yield Forecast: ${result.crop} (${result.year}) — ${result.yield_t_ha.toFixed(2)} t/ha (${result.yield_hg_ha.toLocaleString()} hg/ha)`;
    navigator.clipboard.writeText(text);
    showSuccess("Yield forecast copied to clipboard");
  };

  return (
    <div>
      <PageHeader
        title="Crop yield prediction"
        description="Forecast harvest yields in tonnes per hectare from historical agricultural inputs, rainfall, and regional weather."
      />

      {yieldModel && <Disclosure model={yieldModel} className="mb-6" />}

      {mutation.isError && (
        <Banner
          type="error"
          title="Prediction Failed"
          message={mutation.error?.error?.message || "An unexpected error occurred."}
          className="mb-6"
        />
      )}

      <form onSubmit={handleSubmit((v) => mutation.mutate(v))} className="space-y-5">
        <div className="flex items-center justify-between pb-1 border-b border-border/60">
          <span className="text-xs font-semibold text-muted uppercase tracking-wider">
            Agricultural Parameters
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setValue("crop", "Maize");
                setValue("area", "India");
                setValue("year", 2013);
                setValue("rainfall_mm", 1485.0);
                setValue("pesticides_tonnes", 121.0);
                setValue("temperature_c", 16.37);
              }}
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
            name="crop"
            control={control}
            render={({ field }) => (
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-text">Crop Selection</label>
                <Select
                  value={field.value}
                  onChange={field.onChange}
                  options={crops.map((c) => ({ label: c, value: c }))}
                  placeholder="Select crop..."
                />
              </div>
            )}
          />

          <Controller
            name="area"
            control={control}
            render={({ field }) => (
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-text">
                  Country / Region <span className="text-muted font-normal">(Optional)</span>
                </label>
                <Combobox
                  options={areas.map((a) => ({ label: a, value: a }))}
                  value={field.value || ""}
                  onChange={field.onChange}
                  placeholder="Select country or leave empty for Variant A..."
                />
              </div>
            )}
          />

          <Controller
            name="year"
            control={control}
            render={({ field }) => (
              <Slider label="Harvest Year" value={field.value} onChange={field.onChange} min={1990} max={2026} step={1} hint="Training set: 1990–2013" required />
            )}
          />

          <Controller
            name="temperature_c"
            control={control}
            render={({ field }) => (
              <Slider label="Average Temperature" value={field.value} onChange={field.onChange} min={-10} max={45} step={0.1} unit="°C" required />
            )}
          />

          <Controller
            name="rainfall_mm"
            control={control}
            render={({ field }) => (
              <Slider label="Annual Precipitation" value={field.value} onChange={field.onChange} min={50} max={4000} step={1} unit="mm" required />
            )}
          />

          <Controller
            name="pesticides_tonnes"
            control={control}
            render={({ field }) => (
              <Slider label="Pesticides Quantity" value={field.value} onChange={field.onChange} min={0} max={150000} step={1} unit="t" required />
            )}
          />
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
                <span>Predicting yield...</span>
              </>
            ) : (
              "Predict crop yield"
            )}
          </button>
        </div>
      </form>

      {/* Results Section */}
      <section aria-live="polite" className="mt-8">
        {result && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-5">
            {result.warnings?.map((warn, i) => (
              <Banner key={i} type="warning" title="Agronomic Notice" message={warn} />
            ))}

            <div className="flex flex-col sm:flex-row items-start sm:items-baseline justify-between gap-3 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Estimated Crop Yield</span>
                <div className="flex items-baseline gap-2">
                  <span className="text-4xl font-semibold text-text tabular-nums tracking-tight">
                    {animatedYield}
                  </span>
                  <span className="text-sm font-medium text-muted">tonnes / ha</span>
                </div>
                <div className="text-xs text-muted tabular-nums mt-0.5">
                  ({result.yield_hg_ha.toLocaleString()} hg/ha)
                </div>
              </div>

              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-surface-2 border border-border text-text">
                {result.variant_used === "variant_b_area_specific"
                  ? "Variant B (Area-specific)"
                  : "Variant A (Global fallback)"}
              </span>
            </div>

            {result.prediction_interval_80_t_ha && (
              <PercentileRangeBar
                prediction={result.yield_t_ha}
                interval={result.prediction_interval_80_t_ha}
              />
            )}

            <div className="flex items-center justify-between pt-3 border-t border-border text-xs">
              <span className="text-[11px] text-muted">{result.note}</span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={copyResult}
                  className="h-8 px-3 rounded-md border border-border bg-surface-2 text-xs font-medium text-muted hover:text-text flex items-center gap-1.5 transition-colors"
                >
                  <Copy className="h-3.5 w-3.5" />
                  Copy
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
          </div>
        )}
      </section>
    </div>
  );
};
