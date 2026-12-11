import React, { useState } from "react";
import { useForm, Controller } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import * as z from "zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import {
  FertilizerPredictRequest,
  FertilizerPredictResponse,
  ApiError,
} from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Slider } from "../components/Slider";
import { Combobox } from "../components/Combobox";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { Disclosure } from "../components/Disclosure";
import { useToast } from "../components/Toast";

const fertilizerSchema = z.object({
  soil_type: z.string().min(1, "Please select a soil type"),
  crop_type: z.string().min(1, "Please select a crop type"),
  temperature: z.number().min(0).max(60),
  humidity: z.number().min(0).max(100),
  moisture: z.number().min(0).max(100),
  nitrogen: z.number().min(0).max(150),
  potassium: z.number().min(0).max(150),
  phosphorous: z.number().min(0).max(150),
});

type FertilizerFormData = z.infer<typeof fertilizerSchema>;

const DEFAULT_VALUES: FertilizerFormData = {
  soil_type: "Loamy",
  crop_type: "Sugarcane",
  temperature: 26,
  humidity: 52,
  moisture: 38,
  nitrogen: 37,
  potassium: 0,
  phosphorous: 0,
};

export const FertilizerPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [result, setResult] = useState<FertilizerPredictResponse | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });

  const fertilizerModel = modelsData?.models.find((m) => m.key === "fertilizer_recommendation");
  const soilTypes = options?.fertilizer_recommendation?.soil_types || [
    "Sandy", "Loamy", "Black", "Red", "Clayey",
  ];
  const cropTypes = options?.fertilizer_recommendation?.crop_types || [
    "Maize", "Sugarcane", "Cotton", "Tobacco", "Paddy", "Barley", "Wheat", "Millets", "Oil seeds", "Pulses", "Ground Nuts",
  ];

  const { control, handleSubmit, reset, setValue } = useForm<FertilizerFormData>({
    resolver: zodResolver(fertilizerSchema),
    defaultValues: DEFAULT_VALUES,
  });

  const mutation = useMutation<FertilizerPredictResponse, ApiError, FertilizerPredictRequest>({
    mutationFn: api.predictFertilizer,
    onSuccess: (data) => {
      setResult(data);
      showSuccess(`Recommended fertilizer: ${data.top_fertilizer}`);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const copyResult = () => {
    if (!result) return;
    const text = `Fertilizer Recommendation: ${result.top_fertilizer} (${(result.top_confidence * 100).toFixed(1)}% confidence)`;
    navigator.clipboard.writeText(text);
    showSuccess("Recommendation copied to clipboard");
  };

  return (
    <div>
      <PageHeader
        title="Fertilizer recommendation"
        description="Recommend targeted fertilizers (such as Urea, DAP, 14-35-14, 28-28) from soil moisture, macronutrient deficiencies, and crop selection."
      />

      {fertilizerModel && <Disclosure model={fertilizerModel} className="mb-6" />}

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
            Soil Composition & Target Crop
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setValue("soil_type", "Loamy");
                setValue("crop_type", "Sugarcane");
                setValue("temperature", 26);
                setValue("humidity", 52);
                setValue("moisture", 38);
                setValue("nitrogen", 37);
                setValue("potassium", 0);
                setValue("phosphorous", 0);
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
            name="soil_type"
            control={control}
            render={({ field }) => (
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-text">Soil Type</label>
                <Combobox
                  options={soilTypes.map((s) => ({ label: s, value: s }))}
                  value={field.value}
                  onChange={field.onChange}
                  placeholder="Select or search soil type..."
                />
              </div>
            )}
          />

          <Controller
            name="crop_type"
            control={control}
            render={({ field }) => (
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-medium text-text">Cultivated Crop</label>
                <Combobox
                  options={cropTypes.map((c) => ({ label: c, value: c }))}
                  value={field.value}
                  onChange={field.onChange}
                  placeholder="Select or search crop..."
                />
              </div>
            )}
          />

          <Controller
            name="temperature"
            control={control}
            render={({ field }) => (
              <Slider label="Temperature" value={field.value} onChange={field.onChange} min={10} max={45} unit="°C" required />
            )}
          />

          <Controller
            name="humidity"
            control={control}
            render={({ field }) => (
              <Slider label="Relative Humidity" value={field.value} onChange={field.onChange} min={10} max={100} unit="%" required />
            )}
          />

          <Controller
            name="moisture"
            control={control}
            render={({ field }) => (
              <Slider label="Soil Moisture" value={field.value} onChange={field.onChange} min={10} max={100} unit="%" required />
            )}
          />

          <Controller
            name="nitrogen"
            control={control}
            render={({ field }) => (
              <Slider label="Nitrogen (N)" value={field.value} onChange={field.onChange} min={0} max={100} unit="ratio" required />
            )}
          />

          <Controller
            name="potassium"
            control={control}
            render={({ field }) => (
              <Slider label="Potassium (K)" value={field.value} onChange={field.onChange} min={0} max={100} unit="ratio" required />
            )}
          />

          <Controller
            name="phosphorous"
            control={control}
            render={({ field }) => (
              <Slider label="Phosphorous (P)" value={field.value} onChange={field.onChange} min={0} max={100} unit="ratio" required />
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
                <span>Evaluating nutrients...</span>
              </>
            ) : (
              "Recommend fertilizer"
            )}
          </button>
        </div>
      </form>

      {/* Results Section */}
      <section aria-live="polite" className="mt-8">
        {result && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-5">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Recommended Fertilizer</span>
                <div className="flex items-center gap-3">
                  <span className="text-2xl sm:text-3xl font-semibold text-text">
                    {result.top_fertilizer}
                  </span>
                  <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-accent-deep text-accent border border-accent/30">
                    Highest Match
                  </span>
                </div>
              </div>
              <span className="text-sm font-semibold tabular-nums text-text">
                {(result.top_confidence * 100).toFixed(1)}% confidence
              </span>
            </div>

            <div>
              <div className="text-xs text-muted font-medium mb-3">Ranked Fertilizer Candidates</div>
              <ResultBars
                items={result.recommendations.map((item) => ({
                  label: item.fertilizer,
                  probability: item.probability,
                  percentage: item.confidence_pct,
                }))}
              />
            </div>

            <Banner
              type="info"
              title="Dataset Advisory Notice"
              message="This model was trained on 99 empirical samples. Predictions serve as advisory baselines. Always corroborate with certified soil laboratory tests before mass commercial application."
            />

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
