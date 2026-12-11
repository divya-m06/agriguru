import React from "react";

interface PageHeaderProps {
  title: string;
  description: string;
  className?: string;
}

export const PageHeader: React.FC<PageHeaderProps> = ({
  title,
  description,
  className,
}) => {
  return (
    <header className={className}>
      <h1 className="text-2xl font-semibold tracking-tight text-text">
        {title}
      </h1>
      <p className="mt-1 text-sm text-muted">
        {description}
      </p>
      <div className="mt-4 mb-6 h-px w-full bg-border" />
    </header>
  );
};
