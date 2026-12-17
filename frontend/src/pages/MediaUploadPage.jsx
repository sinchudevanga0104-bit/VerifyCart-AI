import { useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  PlayCircle,
  Sparkles,
  Trash2,
  Video,
} from "lucide-react";
import { ApiError, verifyProduct } from "../api/client.js";
import StatusBanner from "../components/StatusBanner.jsx";
import { useVerification } from "../context/VerificationContext.jsx";
import {
  formatBytes,
  MAX_PRODUCT_IMAGES,
  validateProductImage,
  validateUnboxingVideo,
} from "../utils/fileValidation.js";

export default function MediaUploadPage() {
  const navigate = useNavigate();
  const imageInputRef = useRef(null);
  const referenceInputRef = useRef(null);
  const videoInputRef = useRef(null);

  const {
    backendOrderId,
    orderDetails,
    productImages,
    addProductImages,
    removeProductImage,
    unboxingVideo,
    setUnboxingVideo,
    setVerificationResult,
  } = useVerification();

  const [referenceImage, setReferenceImage] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [feedback, setFeedback] = useState(null);

  function handleImagesSelected(fileList) {
    setFeedback(null);
    const files = Array.from(fileList || []);
    if (!files.length) return;

    if (productImages.length + files.length > MAX_PRODUCT_IMAGES) {
      setFeedback({
        variant: "warning",
        title: "Image limit reached",
        message: `You can attach up to ${MAX_PRODUCT_IMAGES} product photos per verification.`,
      });
      return;
    }

    const validFiles = [];
    for (const file of files) {
      const error = validateProductImage(file);
      if (error) {
        setFeedback({ variant: "error", title: "Invalid image", message: error });
        return;
      }
      validFiles.push(file);
    }

    addProductImages(validFiles);
  }

  function handleVideoSelected(file) {
    setFeedback(null);
    if (!file) return;
    const error = validateUnboxingVideo(file);
    if (error) {
      setFeedback({ variant: "error", title: "Invalid video", message: error });
      return;
    }
    setUnboxingVideo(file);
  }

  async function handleRunVerification() {
    setFeedback(null);
    if (productImages.length === 0 && !unboxingVideo) {
      setFeedback({
        variant: "warning",
        title: "No media attached",
        message: "Upload at least one received product photo or an unboxing video first.",
      });
      return;
    }

    setSubmitting(true);
    try {
      const formData = new FormData();
      if (backendOrderId) {
        formData.append("order_id", String(backendOrderId));
      }
      formData.append("order_details", JSON.stringify(orderDetails));
      productImages.forEach((item) => formData.append("images", item.file));
      if (referenceImage?.file) {
        formData.append("reference_image", referenceImage.file);
      }
      if (unboxingVideo?.file) {
        formData.append("video", unboxingVideo.file);
      }

      const result = await verifyProduct(formData);
      setVerificationResult(result);
      navigate("/results");
    } catch (err) {
      if (err instanceof ApiError && err.isUnimplemented) {
        setFeedback({
          variant: "info",
          title: "Verification ML endpoints pending (Modules 3–11)",
          message:
            "Your product photos and unboxing video are staged cleanly. Open the Results view to inspect the staged comparison layout without fabricated AI scores.",
        });
      } else {
        setFeedback({
          variant: "error",
          title: "Verification request failed",
          message: err instanceof Error ? err.message : "Could not submit verification.",
        });
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <span className="font-mono text-xs uppercase tracking-wider text-indigo-300">
            Step 2 of 2 · Received Evidence
          </span>
          <h1 className="mt-1 text-2xl font-bold text-white sm:text-3xl">
            Product Image & Unboxing Video Upload
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Upload clear angles of the delivered item, visible defects, and all box
            contents, plus an optional unboxing video.
          </p>
        </div>

        <Link
          to="/verify/order"
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs font-medium text-slate-300 hover:border-slate-500 hover:text-white"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Order Details
        </Link>
      </div>

      <StatusBanner
        variant={feedback?.variant}
        title={feedback?.title}
        message={feedback?.message}
      />

      <div className="grid gap-8 lg:grid-cols-12">
        {/* Product Photos */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-5 lg:col-span-7">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold text-white">
                Received Product Photos
              </h2>
              <p className="text-xs text-slate-400">
                Up to {MAX_PRODUCT_IMAGES} images · PNG, JPG, WEBP · Max 10 MB each
              </p>
            </div>
            <span className="rounded-full bg-slate-800 px-2.5 py-1 font-mono text-xs text-slate-300">
              {productImages.length}/{MAX_PRODUCT_IMAGES}
            </span>
          </div>

          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleImagesSelected(e.dataTransfer.files);
            }}
            onClick={() => imageInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") imageInputRef.current?.click();
            }}
            className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-6 text-center transition hover:border-indigo-400/70"
          >
            <Camera className="h-8 w-8 text-indigo-300" />
            <p className="mt-2 text-sm font-medium text-white">
              Click or drop product & accessory photos
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Include front, back, labels, and any suspected scratches or dents
            </p>
            <input
              ref={imageInputRef}
              type="file"
              multiple
              accept="image/png,image/jpeg,image/webp"
              className="hidden"
              onChange={(e) => {
                handleImagesSelected(e.target.files);
                e.target.value = "";
              }}
            />
          </div>

          {productImages.length > 0 && (
            <div className="grid gap-4 sm:grid-cols-2">
              {productImages.map((img) => (
                <div
                  key={img.id}
                  className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950"
                >
                  <img
                    src={img.previewUrl}
                    alt={img.name}
                    className="h-40 w-full object-cover"
                  />
                  <div className="flex items-center justify-between gap-2 p-3">
                    <div className="min-w-0">
                      <p className="truncate text-xs font-medium text-white">
                        {img.name}
                      </p>
                      <p className="text-[11px] text-slate-400">
                        {formatBytes(img.size)}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => removeProductImage(img.id)}
                      aria-label={`Remove ${img.name}`}
                      className="cursor-pointer rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Unboxing Video */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-5 lg:col-span-5">
          <div>
            <h2 className="text-lg font-semibold text-white">
              Unboxing Video (Optional)
            </h2>
            <p className="text-xs text-slate-400">
              MP4, MOV, or WEBM · Max 100 MB (keyframe extraction runs in Module 10)
            </p>
          </div>

          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault();
              handleVideoSelected(e.dataTransfer.files?.[0]);
            }}
            onClick={() => videoInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") videoInputRef.current?.click();
            }}
            className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-6 text-center transition hover:border-indigo-400/70"
          >
            <Video className="h-8 w-8 text-indigo-300" />
            <p className="mt-2 text-sm font-medium text-white">
              Click or drop unboxing video
            </p>
            <p className="mt-1 text-xs text-slate-400">
              Capture sealed label, box opening, and contents
            </p>
            <input
              ref={videoInputRef}
              type="file"
              accept="video/mp4,video/quicktime,video/webm"
              className="hidden"
              onChange={(e) => {
                handleVideoSelected(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </div>

          {unboxingVideo ? (
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950 p-4">
              <video
                src={unboxingVideo.previewUrl}
                controls
                className="max-h-56 w-full rounded-lg bg-black"
              />
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-white">
                    {unboxingVideo.name}
                  </p>
                  <p className="text-[11px] text-slate-400">
                    {formatBytes(unboxingVideo.size)}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setUnboxingVideo(null)}
                  aria-label="Remove unboxing video"
                  className="cursor-pointer rounded-lg border border-slate-800 p-1.5 text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-3 rounded-xl border border-slate-800/80 bg-slate-950/40 p-4 text-xs text-slate-400">
              <PlayCircle className="h-5 w-5 shrink-0 text-slate-500" />
              No unboxing video selected. Photos alone are sufficient for product and damage checks.
            </div>
          )}

          {/* Optional Reference Product Photo for CLIP Image-to-Image Similarity */}
          <div className="border-t border-slate-800 pt-4 space-y-3">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Reference Product Photo (Optional)
              </h3>
              <p className="text-xs text-slate-400">
                Attach the expected listing photo to enable direct CLIP image-to-image comparison.
              </p>
            </div>
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => referenceInputRef.current?.click()}
                className="cursor-pointer rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs font-medium text-slate-200 hover:border-indigo-400"
              >
                {referenceImage ? "Replace Reference Photo" : "Select Reference Photo"}
              </button>
              {referenceImage && (
                <div className="flex min-w-0 flex-1 items-center justify-between gap-2 text-xs text-slate-300">
                  <span className="truncate">{referenceImage.name}</span>
                  <button
                    type="button"
                    onClick={() => setReferenceImage(null)}
                    className="cursor-pointer text-rose-300 hover:text-rose-200"
                  >
                    Remove
                  </button>
                </div>
              )}
              <input
                ref={referenceInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  const err = validateProductImage(file);
                  if (err) {
                    setFeedback({ variant: "error", title: "Invalid reference image", message: err });
                    return;
                  }
                  setReferenceImage({ file, name: file.name });
                }}
              />
            </div>
          </div>
        </section>
      </div>

      {/* Footer Actions */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/50 p-5">
        <div className="text-xs text-slate-400">
          Staged target:{" "}
          <span className="font-medium text-white">
            {orderDetails.productName || orderDetails.category || "Unspecified product"}
          </span>{" "}
          · {productImages.length} photo(s)
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Link
            to="/results"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-4 py-2.5 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white"
          >
            Preview Staged Results
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
          <button
            type="button"
            onClick={handleRunVerification}
            disabled={submitting}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-indigo-500 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-400 disabled:opacity-60"
          >
            <Sparkles className="h-4 w-4" />
            {submitting ? "Submitting..." : "Start AI Verification"}
          </button>
        </div>
      </div>
    </div>
  );
}
