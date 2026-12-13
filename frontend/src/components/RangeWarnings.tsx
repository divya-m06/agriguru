import React from "react";
import { Banner } from "./Banner";

/** Warnings the API sent with a result, such as a value outside the training range. */
export const RangeWarnings: React.FC<{ warnings?: string[] }> = ({ warnings = [] }) =>
  warnings.length > 0 ? (
    <div className="space-y-2">
      {warnings.map((warning) => (
        <Banner key={warning} type="warning" message={warning} />
      ))}
    </div>
  ) : null;
