import React, { useRef, useState, useEffect } from "react";
import { Upload, X, Image as ImageIcon } from "lucide-react";
import { cn } from "../lib/utils";

interface DropzoneProps {
  onFileSelect: (file: File) => void;
  selectedFile: File | null;
  onRemove: () => void;
  maxMb?: number;
  disabled?: boolean;
}

export const Dropzone: React.FC<DropzoneProps> = ({
  onFileSelect,
  selectedFile,
  onRemove,
  maxMb = 8,
  disabled,
}) => {
  const [isDragOver, setIsDragOver] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (selectedFile) {
      const url = URL.createObjectURL(selectedFile);
      setPreviewUrl(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setPreviewUrl(null);
    }
  }, [selectedFile]);

  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (disabled) return;
      const files = e.clipboardData?.files;
      if (files && files.length > 0) {
        const file = files[0];
        if (file.type.startsWith("image/")) {
          onFileSelect(file);
        }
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
          alt="Selected leaf preview"
          className="h-28 w-28 object-cover rounded-md border border-border shrink-0"
        />
        <div className="flex-1 min-w-0 flex flex-col gap-1 text-center sm:text-left">
          <div className="text-sm font-semibold text-text truncate">
            {selectedFile.name}
          </div>
          <div className="text-xs tabular-nums text-muted">
            {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • {selectedFile.type || "image"}
          </div>
          <div className="text-[11px] text-muted">
            Ready for pathology classification and Grad-CAM visual explanation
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
      tabIndex={0}
      onClick={() => inputRef.current?.click()}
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
        accept="image/jpeg,image/png,image/webp"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onFileSelect(e.target.files[0]);
          }
        }}
        className="hidden"
        disabled={disabled}
      />
      <div className="h-10 w-10 rounded-full bg-surface-2 border border-border flex items-center justify-center mb-2.5 text-accent">
        {isDragOver ? <Upload className="h-5 w-5 animate-pulse" /> : <ImageIcon className="h-5 w-5" />}
      </div>
      <div className="text-xs font-medium text-text">
        Click to upload, drag and drop, or paste a leaf photograph
      </div>
      <div className="text-[11px] text-muted mt-1">
        Supports JPG, PNG, WEBP up to {maxMb}MB
      </div>
    </div>
  );
};
