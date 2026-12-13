import React, { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Copy } from "lucide-react";
import { api, errorMessage } from "../api/client";
import { ApiError, DiseasePredictResponse } from "../api/types";
import { PageHeader } from "../components/PageHeader";
import { Dropzone } from "../components/Dropzone";
import { Banner } from "../components/Banner";
import { ResultBars } from "../components/ResultBars";
import { Disclosure } from "../components/Disclosure";
import { CompareSlider } from "../components/CompareSlider";
import { ConfidenceRing } from "../components/ConfidenceRing";
import { Skeleton } from "../components/Skeleton";
import { ModelStatusBanner } from "../components/ModelStatus";
import { useToast } from "../components/Toast";
import { useModelStatus } from "../lib/useModelStatus";
import { diseaseCopyText, leafName, resultName } from "../lib/disease";
import { formatFileSize, formatImageType, formatPercent } from "../lib/format";

export const DiseasePage: React.FC = () => {
  const queryClient = useQueryClient();
  const { showSuccess } = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [gradcamEnabled, setGradcamEnabled] = useState(true);
  const [result, setResult] = useState<DiseasePredictResponse | null>(null);

  const { data: options } = useQuery({ queryKey: ["metaOptions"], queryFn: api.getMetaOptions });
  const { data: modelsData } = useQuery({ queryKey: ["models"], queryFn: api.getModels });
  const { loaded } = useModelStatus("disease_detection");
  const diseaseModel = modelsData?.models.find((m) => m.key === "disease_detection");
  const maxMb = options?.disease_detection.max_upload_mb;
  const acceptedTypes = options?.disease_detection.accepted_formats;

  // One object URL per selected file, revoked when the file changes or the page unmounts.
  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const mutation = useMutation<DiseasePredictResponse, ApiError, { file: File; gradcam: boolean }>({
    mutationFn: ({ file: f, gradcam }) => api.predictDisease(f, gradcam),
    onMutate: () => setResult(null),
    onSuccess: (data) => {
      setResult(data);
      if (data.status !== "rejected") queryClient.invalidateQueries({ queryKey: ["history"] }); // rejected photos are not saved
    },
  });

  const selectFile = (selected: File) => {
    mutation.reset();
    setResult(null);
    // The server checks both limits again, so nothing is lost while the options are still loading.
    if (acceptedTypes && !acceptedTypes.includes(selected.type)) {
      setFile(null);
      setFileError(`"${selected.name}" is not supported. Use one of: ${acceptedTypes.map(formatImageType).join(", ")}.`);
      return;
    }
    if (maxMb && selected.size > maxMb * 1024 * 1024) {
      setFile(null);
      setFileError(`"${selected.name}" is ${formatFileSize(selected.size)}; the limit is ${maxMb} MB.`);
      return;
    }
    setFileError(null);
    setFile(selected);
  };

  const analyze = () => {
    if (!file || mutation.isPending) return;
    mutation.mutate({ file, gradcam: gradcamEnabled });
  };

  const copyResult = () => {
    if (!result || result.status === "rejected") return;
    navigator.clipboard.writeText(diseaseCopyText(result)).then(() => showSuccess("Result copied to clipboard")).catch(() => undefined);
  };

  return (
    <div>
      <PageHeader
        title="Disease detection"
        description="Upload a photo of a single leaf. The model suggests the most likely diseases and shows where it looked."
      />

      {diseaseModel && <Disclosure model={diseaseModel} className="mb-4" />}
      <ModelStatusBanner modelKey="disease_detection" className="mb-4" />

      {fileError && <Banner type="error" title="File not accepted" message={fileError} className="mb-4" />}
      {mutation.isError && (
        <Banner type="error" title="Analysis failed" message={errorMessage(mutation.error)} className="mb-4" />
      )}

      <div className="space-y-4">
        <Dropzone
          onFileSelect={selectFile}
          selectedFile={file}
          previewUrl={previewUrl}
          onRemove={() => {
            setFile(null);
            setResult(null);
            mutation.reset();
          }}
          acceptedTypes={acceptedTypes}
          maxMb={maxMb}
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
              <span>Show where the model looked (Grad-CAM)</span>
            </label>
            <button
              type="button"
              onClick={analyze}
              disabled={mutation.isPending || loaded === false}
              aria-busy={mutation.isPending}
              className="h-10 sm:h-9 px-5 rounded-md bg-accent text-on-accent font-semibold text-xs hover:bg-accent-strong transition-colors flex items-center justify-center gap-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:opacity-50 disabled:cursor-not-allowed w-full sm:w-auto shadow-sm"
            >
              {mutation.isPending ? (
                <>
                  <span className="h-3 w-3 border-2 border-on-accent/30 border-t-on-accent rounded-full animate-spin" aria-hidden="true" />
                  <span>Analyzing…</span>
                </>
              ) : (
                "Analyze leaf"
              )}
            </button>
          </div>
        )}
      </div>

      {mutation.isPending && (
        <div className="mt-8 space-y-4" aria-hidden="true">
          <Skeleton className="h-28 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      )}

      <section aria-live="polite" className="mt-8">
        {result?.status === "rejected" && !mutation.isPending && (
          <p className="rounded-card border border-border bg-surface p-5 text-sm text-text animate-slide-up shadow-sm">
            {result.message}
          </p>
        )}
        {result && result.status !== "rejected" && !mutation.isPending && (
          <div className="rounded-card border border-border bg-surface p-5 animate-slide-up shadow-sm space-y-6">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 border-b border-border pb-4">
              <div>
                <span className="text-xs text-muted block mb-1 font-medium">Most likely</span>
                <span className="text-2xl sm:text-3xl font-semibold text-text">{resultName(result)}</span>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                {result.status === "uncertain" && (
                  <span className="text-xs text-muted" title={result.message ?? undefined}>
                    Low confidence
                  </span>
                )}
                <ConfidenceRing percentage={result.confidence * 100} label="Model confidence" />
              </div>
            </div>

            <div>
              <div className="text-xs text-muted font-medium mb-3">Top {result.top_predictions.length} candidates</div>
              <ResultBars
                items={result.top_predictions.map((p) => ({
                  label: leafName(p.crop_name, p.disease_name),
                  probability: p.confidence,
                  percentage: formatPercent(p.confidence),
                }))}
              />
            </div>

            {result.gradcam_base64 && previewUrl && (
              <div className="border-t border-border pt-5">
                <span className="text-xs font-semibold text-text block mb-1">Grad-CAM: where the model looked</span>
                <p className="text-[11px] text-muted mb-3">
                  Red areas influenced the top prediction most.
                </p>
                <CompareSlider originalSrc={previewUrl} overlaySrc={`data:image/png;base64,${result.gradcam_base64}`} />
              </div>
            )}

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-4 border-t border-border">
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
