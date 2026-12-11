import React from "react";
import { cn } from "../lib/utils";

interface SkeletonProps {
  className?: string;
}

export const Skeleton: React.FC<SkeletonProps> = ({ className }) => {
  return (
    <div
      className={cn(
        "rounded-md bg-surface-2 animate-shimmer border border-border/40",
        className
      )}
    />
  );
};
