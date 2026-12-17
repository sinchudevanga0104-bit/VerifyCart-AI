import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { getHealth, getStoredAuth, setStoredAuth } from "../api/client.js";

const INITIAL_ORDER_DETAILS = {
  orderId: "",
  productName: "",
  category: "Smartphone",
  brand: "",
  colour: "",
  quantity: 1,
  price: "",
  expectedAccessories: ["Main Product", "Charging Cable"],
};

const VerificationContext = createContext(null);

export function VerificationProvider({ children }) {
  // Backend health state
  const [health, setHealth] = useState(null);
  const [healthStatus, setHealthStatus] = useState("checking");
  const [healthError, setHealthError] = useState("");

  // Auth session state (populated only after real Module 3 login/register)
  const [auth, setAuthState] = useState(() => getStoredAuth());

  // Local verification draft (user-uploaded files & manually entered order details)
  const [orderFile, setOrderFileState] = useState(null);
  const [backendOrderId, setBackendOrderId] = useState(null);
  const [orderDetails, setOrderDetails] = useState(INITIAL_ORDER_DETAILS);
  const [productImages, setProductImagesState] = useState([]);
  const [unboxingVideo, setUnboxingVideoState] = useState(null);

  // Latest backend verification response (null until Module 3–11 APIs respond)
  const [verificationResult, setVerificationResult] = useState(null);

  // Track active blob URLs so we revoke them cleanly on replace/unmount
  const activeUrlsRef = useRef(new Set());

  const createTrackedUrl = useCallback((file) => {
    const url = URL.createObjectURL(file);
    activeUrlsRef.current.add(url);
    return url;
  }, []);

  const revokeTrackedUrl = useCallback((url) => {
    if (url && activeUrlsRef.current.has(url)) {
      URL.revokeObjectURL(url);
      activeUrlsRef.current.delete(url);
    }
  }, []);

  useEffect(() => {
    const urls = activeUrlsRef.current;
    return () => {
      urls.forEach((url) => URL.revokeObjectURL(url));
      urls.clear();
    };
  }, []);

  const refreshHealth = useCallback(async () => {
    setHealthStatus("checking");
    setHealthError("");
    try {
      const data = await getHealth();
      setHealth(data);
      setHealthStatus("connected");
    } catch (err) {
      setHealth(null);
      setHealthStatus("offline");
      setHealthError(err instanceof Error ? err.message : "Backend offline.");
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const setSession = useCallback((token, user) => {
    setStoredAuth(token, user);
    setAuthState({ token, user });
  }, []);

  const logout = useCallback(() => {
    setStoredAuth(null, null);
    setAuthState({ token: null, user: null });
  }, []);

  const setOrderFile = useCallback(
    (file) => {
      setOrderFileState((prev) => {
        if (prev?.previewUrl) revokeTrackedUrl(prev.previewUrl);
        if (!file) return null;
        const isImage = file.type.startsWith("image/");
        return {
          file,
          name: file.name,
          size: file.size,
          type: file.type,
          previewUrl: isImage ? createTrackedUrl(file) : null,
        };
      });
    },
    [createTrackedUrl, revokeTrackedUrl]
  );

  const addProductImages = useCallback(
    (files) => {
      const entries = files.map((file) => ({
        id: `${file.name}-${file.size}-${crypto.randomUUID()}`,
        file,
        name: file.name,
        size: file.size,
        type: file.type,
        previewUrl: createTrackedUrl(file),
      }));
      setProductImagesState((prev) => [...prev, ...entries]);
    },
    [createTrackedUrl]
  );

  const removeProductImage = useCallback(
    (imageId) => {
      setProductImagesState((prev) => {
        const target = prev.find((item) => item.id === imageId);
        if (target?.previewUrl) revokeTrackedUrl(target.previewUrl);
        return prev.filter((item) => item.id !== imageId);
      });
    },
    [revokeTrackedUrl]
  );

  const setUnboxingVideo = useCallback(
    (file) => {
      setUnboxingVideoState((prev) => {
        if (prev?.previewUrl) revokeTrackedUrl(prev.previewUrl);
        if (!file) return null;
        return {
          file,
          name: file.name,
          size: file.size,
          type: file.type,
          previewUrl: createTrackedUrl(file),
        };
      });
    },
    [createTrackedUrl, revokeTrackedUrl]
  );

  const resetDraft = useCallback(() => {
    setOrderFile(null);
    setBackendOrderId(null);
    setProductImagesState((prev) => {
      prev.forEach((item) => revokeTrackedUrl(item.previewUrl));
      return [];
    });
    setUnboxingVideo(null);
    setOrderDetails(INITIAL_ORDER_DETAILS);
    setVerificationResult(null);
  }, [revokeTrackedUrl, setOrderFile, setUnboxingVideo]);

  const value = useMemo(
    () => ({
      health,
      healthStatus,
      healthError,
      refreshHealth,
      auth,
      setSession,
      logout,
      orderFile,
      setOrderFile,
      backendOrderId,
      setBackendOrderId,
      orderDetails,
      setOrderDetails,
      productImages,
      addProductImages,
      removeProductImage,
      unboxingVideo,
      setUnboxingVideo,
      verificationResult,
      setVerificationResult,
      resetDraft,
    }),
    [
      health,
      healthStatus,
      healthError,
      refreshHealth,
      auth,
      setSession,
      logout,
      orderFile,
      setOrderFile,
      backendOrderId,
      orderDetails,
      productImages,
      addProductImages,
      removeProductImage,
      unboxingVideo,
      setUnboxingVideo,
      verificationResult,
      resetDraft,
    ]
  );

  return (
    <VerificationContext.Provider value={value}>
      {children}
    </VerificationContext.Provider>
  );
}

export function useVerification() {
  const ctx = useContext(VerificationContext);
  if (!ctx) {
    throw new Error("useVerification must be used inside VerificationProvider.");
  }
  return ctx;
}
