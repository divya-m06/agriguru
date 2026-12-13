import React from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Layout } from "./components/Layout";
import { OverviewPage } from "./pages/Overview";
import { CropPage } from "./pages/CropPage";
import { DiseasePage } from "./pages/DiseasePage";
import { YieldPage } from "./pages/YieldPage";
import { FertilizerPage } from "./pages/FertilizerPage";
import { HistoryPage } from "./pages/HistoryPage";

import { ToastProvider } from "./components/Toast";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
      staleTime: 60 * 1000,
    },
  },
});

export const App: React.FC = () => {
  return (
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Routes>
          <Route path="/" element={<Layout />}>
            <Route index element={<OverviewPage />} />
            <Route path="crop" element={<CropPage />} />
            <Route path="disease" element={<DiseasePage />} />
            <Route path="yield" element={<YieldPage />} />
            <Route path="fertilizer" element={<FertilizerPage />} />
            <Route path="history" element={<HistoryPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
      </ToastProvider>
    </QueryClientProvider>
  );
};

export default App;
