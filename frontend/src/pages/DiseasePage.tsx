import React, { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { DiseasePredictResponse, ApiError } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Dropzone } from "../components/Dropzone";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { Disclosure } from "../components/Disclosure";
import { CompareSlider } from "../components/CompareSlider";
import { ConfidenceRing } from "../components/ConfidenceRing";
import { Skeleton } from "../components/Skeleton";
import { useToast } from "../components/Toast";

export const DiseasePage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [gradcamEnabled, setGradcamEnabled] = useState(true);
  const [result, setResult] = useState<DiseasePredictResponse | null>(null);

  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const diseaseModel = modelsData?.models.find((m) => m.key === "disease_detection");

  const mutation = useMutation<DiseasePredictResponse, ApiError, void>({
    mutationFn: () => {
      if (!file) throw new Error("Please select a leaf photograph first.");
      return api.predictDisease(file, gradcamEnabled);
    },
    onSuccess: (data) => {
      setResult(data);
      showSuccess(`Pathology diagnosed: ${data.predicted_crop} — ${data.predicted_disease}`);
      queryClient.invalidateQueries({ queryKey: ["history"] });
    },
  });

  const copyResult = () => {
    if (!result) return;
    const text = `Disease Diagnosis: ${result.predicted_crop} — ${result.predicted_disease} (${(result.confidence * 100).toFixed(1)}% confidence)`;
    navigator.clipboard.writeText(text);
    showSuccess("Diagnosis copied to clipboard");
  };

  return (
    <div>
      <PageHeader
        title="Disease detection"
        description="Diagnose 38 plant pathologies using deep learning computer vision, with calibrated uncertainty detection and Grad-CAM visual attention overlays."
      />

      {diseaseModel && <Disclosure model={diseaseModel} className="mb-6" />}

      {mutation.isError && (
        <Banner
          type="error"
          title="Analysis Failed"
          message={mutation.error?.error?.message || "An unexpected error occurred."}
          className="mb-6"
        />
      )}

      {/* Upload Dropzone */}
      <div className="space-y-4">
        <Dropzone
          onFileSelect={(selected) => {
            setFile(selected);
            setResult(null);
          }}
          selectedFile={file}
          onRemove={() => {
            setFile(null);
            setResult(null);
          }}
          maxMb={8}
          disabled={mutation.isPending}
        />

        {file && (
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 pt-1">
            <label className="flex items-center gap-2 text-xs text-text select-none cursor-pointer">
              <input
                type="checkbox"
                checked={gradcamEnabled}
                onChange={(e) => setGradcamEnabled(e.target.checked)}
                className="rounded border-border text-accent focus:ring-accent h-4 w-4 bg-surface"
              />
              <span>Generate Grad-CAM visual attention overlay</span>
            </label>

            <button
              type="button"
              onClick={() => mutation.mutate()}
              disabled={mutation.isPending}
              className="h-9 px-5 rounded-md bg-accent text-on-accent font-semibold text-xs hover:bg-accent-strong transition-colors flex items-center justify-center gap-2 focus:outline-none focus:ring-2 focus:ring-accent disabled:opacity-50 min-h-[40px] sm:min-h-[36px] w-full sm:w-auto shadow-sm"
            >
              {mutation.isPending ? (
                <>
                  <span className="h-3 w-3 border-2 border-on-accent/30 border-t-on-accent rounded-full animate-spin" />
                  <span>Analyzing pathology...</span>
                </>
              ) : (
                "Analyze leaf"
              )}
            </button>
          </div>
        )}
      </div>

      {/* Loading Skeleton */}
      {mutation.isPending && (
        <div className="mt-8 space-y-4">
          <Skeleton className="h-28 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      )}

      {/* Results Section */}
      <section aria-live="polite" className="mt-8">
        {result && !mutation.isPending && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-6">
            {/* Uncertainty Warning */}
            {result.uncertain && (
              <Banner
                type="warning"
                title="Low Confidence / Uncertain Result"
                message="The model is unsure about this classification (calibrated confidence below 65%). For higher accuracy, ensure a clear close-up photograph of a single leaf under uniform natural lighting."
              />
            )}

            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Pathology Diagnosis</span>
                <div className="flex items-baseline gap-2 flex-wrap">
                  <span className="text-2xl sm:text-3xl font-semibold text-text">
                    {result.predicted_crop}
                  </span>
                  <span className="text-xl sm:text-2xl text-muted font-normal">
                    — {result.predicted_disease}
                  </span>
                </div>
              </div>

              <ConfidenceRing percentage={result.confidence * 100} label="Diagnosis Confidence" />
            </div>

            {/* Top 3 Ranked */}
            <div>
              <div className="text-xs text-muted font-medium mb-3">Top 3 Candidate Pathologies</div>
              <ResultBars
                items={result.top_predictions.map((p) => ({
                  label: `${p.crop_name} — ${p.disease_name}`,
                  probability: p.confidence,
                  percentage: p.percentage,
                }))}
              />
            </div>

            {/* Grad-CAM Compare Slider */}
            {result.gradcam_base64 && file && (
              <div className="border-t border-border pt-5">
                <span className="text-xs font-semibold text-text block mb-3">
                  Grad-CAM Visual Attention Explanation
                </span>
                <CompareSlider
                  originalSrc={URL.createObjectURL(file)}
                  overlaySrc={`data:image/png;base64,${result.gradcam_base64}`}
                />
              </div>
            )}

            <div className="flex items-center justify-between pt-4 border-t border-border text-xs">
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
                  onClick={() => mutation.mutate()}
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
