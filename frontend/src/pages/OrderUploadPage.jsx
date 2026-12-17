import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ArrowRight,
  FileText,
  Plus,
  ScanText,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { ApiError, extractOrderDetails, updateOrderDetails } from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";
import { formatBytes, validateOrderFile } from "../utils/fileValidation.js";

const CATEGORIES = ["Smartphone", "Headphones", "Charger", "Cable", "Other"];

export default function OrderUploadPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);
  const {
    orderFile,
    setOrderFile,
    backendOrderId,
    setBackendOrderId,
    orderDetails,
    setOrderDetails,
  } = useVerification();

  const [newAccessory, setNewAccessory] = useState("");
  const [extracting, setExtracting] = useState(false);
  const [ocrMeta, setOcrMeta] = useState(null);
  const [feedback, setFeedback] = useState(null);

  function handleFileSelection(file) {
    setFeedback(null);
    const error = validateOrderFile(file);
    if (error) {
      setFeedback({ variant: "error", title: "Invalid order file", message: error });
      return;
    }
    setOrderFile(file);
  }

  function handleDrop(event) {
    event.preventDefault();
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) handleFileSelection(dropped);
  }

  async function handleOcrExtract() {
    if (!orderFile?.file) {
      setFeedback({
        variant: "warning",
        title: "Upload an invoice first",
        message: "Select an order screenshot or PDF before running OCR extraction.",
      });
      return;
    }

    setExtracting(true);
    setFeedback(null);
    try {
      const response = await extractOrderDetails(orderFile.file);
      if (response.order_id) {
        setBackendOrderId(response.order_id);
      }

      if (response.extracted) {
        const ext = response.extracted;
        setOcrMeta({
          confidence: response.ocr_confidence,
          rawLines: ext.raw_lines || [],
        });
        setOrderDetails((prev) => {
          const mergedAccessories =
            ext.expected_accessories?.length > 0
              ? Array.from(
                  new Set([
                    ...prev.expectedAccessories,
                    ...ext.expected_accessories,
                  ])
                )
              : prev.expectedAccessories;

          return {
            ...prev,
            orderId: ext.order_id ?? prev.orderId,
            category:
              ext.category && CATEGORIES.includes(ext.category)
                ? ext.category
                : prev.category,
            productName: ext.product ?? prev.productName,
            brand: ext.brand ?? prev.brand,
            colour: ext.colour ?? prev.colour,
            quantity: ext.quantity ?? prev.quantity,
            price: ext.price ?? prev.price,
            expectedAccessories: mergedAccessories,
          };
        });
        setFeedback({
          variant: "success",
          title: `Order details extracted${
            response.ocr_confidence != null
              ? ` (mean OCR confidence: ${(response.ocr_confidence * 100).toFixed(1)}%)`
              : ""
          }`,
          message: response.message,
        });
      } else {
        setOcrMeta(null);
        setFeedback({
          variant: response.ocr_status === "no_text_detected" ? "warning" : "info",
          title: `Invoice saved as Order #${response.order_id}`,
          message: response.message,
        });
      }
    } catch (err) {
      if (err instanceof ApiError && err.isUnimplemented) {
        setFeedback({
          variant: "info",
          title: "PaddleOCR extraction connects in Modules 3 & 5",
          message:
            "Your uploaded invoice is staged locally. Enter or adjust the order details and expected accessories manually on the right to continue.",
        });
      } else {
        setFeedback({
          variant: "error",
          title: "OCR extraction failed",
          message: err instanceof Error ? err.message : "Could not extract order details.",
        });
      }
    } finally {
      setExtracting(false);
    }
  }

  function updateField(field, value) {
    setOrderDetails((prev) => ({ ...prev, [field]: value }));
  }

  function handleAddAccessory(event) {
    event.preventDefault();
    const trimmed = newAccessory.trim();
    if (!trimmed) return;
    if (orderDetails.expectedAccessories.includes(trimmed)) {
      setNewAccessory("");
      return;
    }
    setOrderDetails((prev) => ({
      ...prev,
      expectedAccessories: [...prev.expectedAccessories, trimmed],
    }));
    setNewAccessory("");
  }

  function handleRemoveAccessory(item) {
    setOrderDetails((prev) => ({
      ...prev,
      expectedAccessories: prev.expectedAccessories.filter((acc) => acc !== item),
    }));
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="font-mono text-xs uppercase tracking-wider text-indigo-300">
            Step 1 of 2 · Order Context
          </span>
          <h1 className="mt-1 text-2xl font-bold text-white sm:text-3xl">
            Order Screenshot & Expected Contents
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload an invoice or order confirmation screenshot, review product
            details, and specify every expected in-box accessory.
          </p>
        </div>
      </div>

      <StatusBanner
        variant={feedback?.variant}
        title={feedback?.title}
        message={feedback?.message}
      />

      <div className="grid gap-8 lg:grid-cols-12">
        {/* Left column: Upload & Preview */}
        <section className="space-y-4 lg:col-span-5">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
            }}
            className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-8 text-center transition hover:border-indigo-400/70 hover:bg-slate-900"
          >
            <UploadCloud className="h-10 w-10 text-indigo-300" />
            <p className="mt-3 text-sm font-medium text-white">
              Drop order screenshot or invoice here
            </p>
            <p className="mt-1 text-xs text-slate-400">
              PNG, JPG, WEBP, or PDF · Max 10 MB
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp,.pdf,image/png,image/jpeg,image/webp,application/pdf"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFileSelection(file);
                e.target.value = "";
              }}
            />
          </div>

          {orderFile && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-white">
                    {orderFile.name}
                  </p>
                  <p className="text-xs text-slate-400">
                    {formatBytes(orderFile.size)}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setOrderFile(null)}
                  aria-label="Remove order file"
                  className="cursor-pointer rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>

              {orderFile.previewUrl ? (
                <img
                  src={orderFile.previewUrl}
                  alt="Uploaded order confirmation preview"
                  className="max-h-72 w-full rounded-xl border border-slate-800 bg-slate-950 object-contain"
                />
              ) : (
                <div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-950 p-4 text-xs text-slate-300">
                  <FileText className="h-6 w-6 text-indigo-300" />
                  PDF invoice staged for backend OCR extraction.
                </div>
              )}

              <button
                type="button"
                onClick={handleOcrExtract}
                disabled={extracting}
                className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-4 py-2.5 text-xs font-semibold text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-60"
              >
                <ScanText className="h-4 w-4" />
                {extracting ? "Running PaddleOCR..." : "Extract Order Details (OCR)"}
              </button>

              {ocrMeta?.rawLines?.length > 0 && (
                <details className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs text-slate-300">
                  <summary className="cursor-pointer font-medium text-indigo-300">
                    View extracted OCR lines ({ocrMeta.rawLines.length})
                  </summary>
                  <ul className="mt-2 space-y-1 font-mono text-[11px] text-slate-400">
                    {ocrMeta.rawLines.map((line, index) => (
                      <li key={`${index}-${line}`}>{line}</li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          )}
        </section>

        {/* Right column: Editable Order Fields + Expected Accessories */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-6 lg:col-span-7">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Order Details (Editable)
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Correct extracted fields or fill them manually before comparing the
              received delivery.
            </p>
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Order Reference (Optional)
              </label>
              <input
                type="text"
                value={orderDetails.orderId}
                onChange={(e) => updateField("orderId", e.target.value)}
                placeholder="e.g. ORD-2026-8841"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Product Category
              </label>
              <select
                value={orderDetails.category}
                onChange={(e) => updateField("category", e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-400 focus:outline-none"
              >
                {CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-1.5 sm:col-span-2">
              <label className="block text-xs font-medium text-slate-300">
                Product Model / Title
              </label>
              <input
                type="text"
                value={orderDetails.productName}
                onChange={(e) => updateField("productName", e.target.value)}
                placeholder="e.g. Sony WH-1000XM5 Wireless Headphones"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Brand
              </label>
              <input
                type="text"
                value={orderDetails.brand}
                onChange={(e) => updateField("brand", e.target.value)}
                placeholder="e.g. Sony"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Colour
              </label>
              <input
                type="text"
                value={orderDetails.colour}
                onChange={(e) => updateField("colour", e.target.value)}
                placeholder="e.g. Black"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Quantity
              </label>
              <input
                type="number"
                min={1}
                value={orderDetails.quantity}
                onChange={(e) =>
                  updateField("quantity", Math.max(1, Number(e.target.value) || 1))
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-300">
                Price
              </label>
              <input
                type="text"
                value={orderDetails.price}
                onChange={(e) => updateField("price", e.target.value)}
                placeholder="e.g. ₹4,999"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
            </div>
          </div>

          {/* Expected Accessories */}
          <div className="border-t border-slate-800 pt-5 space-y-3">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Expected Package Accessories
              </h3>
              <p className="text-xs text-slate-400">
                Add items expected inside the box (used by the Module 9 accessory checklist).
              </p>
            </div>

            <form onSubmit={handleAddAccessory} className="flex gap-2">
              <input
                type="text"
                value={newAccessory}
                onChange={(e) => setNewAccessory(e.target.value)}
                placeholder="Add accessory (e.g. Charging adapter, SIM ejector pin)"
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-400 focus:outline-none"
              />
              <button
                type="submit"
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white transition hover:border-slate-500"
              >
                <Plus className="h-3.5 w-3.5" />
                Add
              </button>
            </form>

            <div className="flex flex-wrap gap-2">
              {orderDetails.expectedAccessories.map((item) => (
                <span
                  key={item}
                  className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-200"
                >
                  {item}
                  <button
                    type="button"
                    onClick={() => handleRemoveAccessory(item)}
                    aria-label={`Remove ${item}`}
                    className="cursor-pointer text-slate-400 hover:text-rose-300"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </span>
              ))}
            </div>
          </div>

          <div className="flex justify-end border-t border-slate-800 pt-4">
            <button
              type="button"
              onClick={async () => {
                if (backendOrderId) {
                  try {
                    await updateOrderDetails(backendOrderId, orderDetails);
                  } catch {
                    // Local draft still persists in context for MediaUploadPage
                  }
                }
                navigate("/verify/media");
              }}
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-500 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400"
            >
              Continue to Product Media Upload
              <ArrowRight className="h-4 w-4" />
            </button>
          </div>
        </section>
      </div>
    </div>
  );
}
