export const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

const TOKEN_STORAGE_KEY = "verifycart_access_token";
const USER_STORAGE_KEY = "verifycart_user";

export class ApiError extends Error {
  constructor(message, { status = 0, isUnimplemented = false, payload = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isUnimplemented = isUnimplemented;
    this.payload = payload;
  }
}

export function getStoredAuth() {
  try {
    const token = localStorage.getItem(TOKEN_STORAGE_KEY);
    const rawUser = localStorage.getItem(USER_STORAGE_KEY);
    return {
      token: token || null,
      user: rawUser ? JSON.parse(rawUser) : null,
    };
  } catch {
    return { token: null, user: null };
  }
}

export function setStoredAuth(token, user) {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
  if (user) {
    localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
  } else {
    localStorage.removeItem(USER_STORAGE_KEY);
  }
}

async function throwIfBadResponse(response, fallbackMessage, pathForNotice = null) {
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json().catch(() => null)
    : null;

  if (!response.ok) {
    const isUnimplemented = response.status === 404 || response.status === 501;
    const message =
      isUnimplemented && pathForNotice
        ? `Endpoint ${pathForNotice} is not active yet — backend API routes are scheduled for Module 3.`
        : payload?.detail || fallbackMessage;
    throw new ApiError(message, {
      status: response.status,
      isUnimplemented,
      payload,
    });
  }

  return payload;
}

async function apiRequest(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const { token } = getStoredAuth();

  const headers = new Headers(options.headers || {});
  headers.set("Accept", "application/json");
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response;
  try {
    response = await fetch(url, { ...options, headers });
  } catch {
    throw new ApiError(
      `Unable to reach the FastAPI server at ${url}. Ensure uvicorn is running.`,
      { status: 0 }
    );
  }

  return throwIfBadResponse(
    response,
    `Request failed with HTTP ${response.status}.`,
    path
  );
}

export function getHealth() {
  return apiRequest("/api/health");
}

export function registerUser(data) {
  return apiRequest("/api/register", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export function loginUser(data) {
  return apiRequest("/api/login", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export function extractOrderDetails(file) {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest("/api/orders/extract", {
    method: "POST",
    body: formData,
  });
}

export function updateOrderDetails(orderId, data) {
  return apiRequest(`/api/orders/${encodeURIComponent(orderId)}`, {
    method: "PATCH",
    body: JSON.stringify(data),
  });
}

export function verifyProduct(formData) {
  return apiRequest("/api/verify/product", {
    method: "POST",
    body: formData,
  });
}

export function verifyDamage(formData) {
  return apiRequest("/api/verify/damage", {
    method: "POST",
    body: formData,
  });
}

export function verifyAccessories(formData) {
  return apiRequest("/api/verify/accessories", {
    method: "POST",
    body: formData,
  });
}

export function verifyVideo(formData) {
  return apiRequest("/api/verify/video", {
    method: "POST",
    body: formData,
  });
}

export function fetchHistory() {
  return apiRequest("/api/history");
}

export function fetchReport(reportId) {
  return apiRequest(`/api/reports/${encodeURIComponent(reportId)}`);
}

export function explainVerification(data) {
  return apiRequest("/api/ai/explain", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export function draftComplaint(data) {
  return apiRequest("/api/ai/complaint", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export function askVerificationChat(data) {
  return apiRequest("/api/ai/chat", {
    method: "POST",
    body: JSON.stringify(data),
  });
}

export function saveReportReview(reportId, data) {
  return apiRequest(`/api/reports/${encodeURIComponent(reportId)}/review`, {
    method: "PATCH",
    body: JSON.stringify(data),
  });
}

export async function downloadReportPdf(reportId, filename) {
  const url = `${API_BASE}/api/reports/${encodeURIComponent(reportId)}/pdf`;
  const { token } = getStoredAuth();
  const headers = new Headers({ Accept: "application/pdf" });
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let response;
  try {
    response = await fetch(url, { headers });
  } catch {
    throw new ApiError(
      `Unable to reach the FastAPI server at ${url}. Ensure uvicorn is running.`,
      { status: 0 }
    );
  }

  if (!response.ok) {
    await throwIfBadResponse(
      response,
      `Failed to download PDF (HTTP ${response.status}).`
    );
  }

  const blob = await response.blob();
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename || `verifycart-report-${reportId}.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(objectUrl);
}
