import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout.jsx";
import { VerificationProvider } from "./context/VerificationContext.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import LandingPage from "./pages/LandingPage.jsx";
import LoginPage from "./pages/LoginPage.jsx";
import MediaUploadPage from "./pages/MediaUploadPage.jsx";
import OrderUploadPage from "./pages/OrderUploadPage.jsx";
import RegisterPage from "./pages/RegisterPage.jsx";
import ReportPage from "./pages/ReportPage.jsx";
import VerificationHistoryPage from "./pages/VerificationHistoryPage.jsx";
import VerificationResultsPage from "./pages/VerificationResultsPage.jsx";

export default function App() {
  return (
    <VerificationProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<LandingPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/verify/order" element={<OrderUploadPage />} />
            <Route path="/verify/media" element={<MediaUploadPage />} />
            <Route path="/results" element={<VerificationResultsPage />} />
            <Route path="/history" element={<VerificationHistoryPage />} />
            <Route path="/reports" element={<Navigate to="/reports/draft" replace />} />
            <Route path="/reports/:id" element={<ReportPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </VerificationProvider>
  );
}
