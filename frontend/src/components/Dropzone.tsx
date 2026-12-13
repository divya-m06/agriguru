import React, { useRef, useState, useEffect } from "react";
import { Upload, X, Image as ImageIcon } from "lucide-react";
import { formatFileSize, formatImageType } from "../lib/format";
import { cn } from "../lib/utils";

interface DropzoneProps {
  onFileSelect: (file: File) => void;
  selectedFile: File | null;
  previewUrl: string | null;
  onRemove: () => void;
  /** MIME types and size limit from /meta/options; undefined until they are loaded. */
  acceptedTypes?: string[];
  maxMb?: number;
  disabled?: boolean;
}

export const Dropzone: React.FC<DropzoneProps> = ({
  onFileSelect,
  selectedFile,
  previewUrl,
  onRemove,
  acceptedTypes,
  maxMb,
  disabled,
}) => {
  const [isDragOver, setIsDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (disabled) return;
      const files = e.clipboardData?.files;
      if (files && files.length > 0) {
        const file = files[0];
        onFileSelect(file); // the page validates type and size
      }
    };
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [disabled, onFileSelect]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (disabled) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onFileSelect(e.dataTransfer.files[0]);
    }
  };

  if (selectedFile && previewUrl) {
    return (
      <div className="relative rounded-card border border-border bg-surface p-3.5 flex flex-col sm:flex-row items-center gap-4">
        <img
          src={previewUrl}
          alt="Selected leaf"
          className="h-28 w-28 object-cover rounded-md border border-border shrink-0"
        />
        <div className="flex-1 min-w-0 flex flex-col gap-1 text-center sm:text-left">
          <div className="text-sm font-semibold text-text truncate">
            {selectedFile.name}
          </div>
          <div className="text-xs tabular-nums text-muted">
            {formatFileSize(selectedFile.size)}, {formatImageType(selectedFile.type)}
          </div>
        </div>
        <button
          type="button"
          onClick={onRemove}
          disabled={disabled}
          className="h-8 px-3 rounded-md border border-border bg-surface-2 text-xs font-medium text-muted hover:text-error hover:border-error/40 flex items-center gap-1.5 focus:outline-none focus:ring-1 focus:ring-accent transition-colors"
        >
          <X className="h-3.5 w-3.5" />
          Remove
        </button>
      </div>
    );
  }

  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-label="Upload a leaf photo"
      aria-disabled={disabled}
      onClick={() => !disabled && inputRef.current?.click()}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={cn(
        "flex flex-col items-center justify-center p-8 rounded-card border-2 border-dashed border-border bg-surface transition-all cursor-pointer text-center focus:outline-none focus:ring-2 focus:ring-accent",
        isDragOver ? "border-accent bg-accent-deep/15" : "hover:border-border-strong hover:bg-surface-2",
        disabled && "opacity-50 cursor-not-allowed"
      )}
    >
      <input
        ref={inputRef}
        type="file"
        accept={acceptedTypes?.join(",") ?? "image/*"}
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onFileSelect(e.target.files[0]);
          }
          e.target.value = ""; // allow choosing the same file again
        }}
        className="hidden"
        disabled={disabled}
      />
      <div className="h-10 w-10 rounded-full bg-surface-2 border border-border flex items-center justify-center mb-2.5 text-accent">
        {isDragOver ? <Upload className="h-5 w-5 animate-pulse" /> : <ImageIcon className="h-5 w-5" />}
      </div>
      <div className="text-xs font-medium text-text">
        Click to choose a leaf photo, or drag, drop or paste one here
      </div>
      <div className="text-[11px] text-muted mt-1">
        {acceptedTypes && maxMb ? `${acceptedTypes.map(formatImageType).join(", ")} up to ${maxMb} MB` : "\u00a0"}
      </div>
    </div>
  );
};
