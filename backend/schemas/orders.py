"""Pydantic schemas for order uploads, OCR extraction, and editable metadata."""

from pydantic import AliasChoices, BaseModel, Field


class OrderDetailsInput(BaseModel):
    """Order metadata accepted from frontend forms (camelCase or snake_case)."""

    order_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("order_id", "orderId"),
        max_length=100,
    )
    category: str = Field(default="Other", max_length=80)
    product_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("product_name", "productName"),
        max_length=255,
    )
    brand: str | None = Field(default=None, max_length=120)
    colour: str | None = Field(default=None, max_length=80)
    quantity: int = Field(default=1, ge=1, le=100)
    price: str | None = Field(default=None, max_length=64)
    expected_accessories: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("expected_accessories", "expectedAccessories"),
    )


class ExtractedOrderData(BaseModel):
    """Structured order JSON returned by the Module 5 PaddleOCR pipeline."""

    order_id: str | None = None
    product: str | None = None
    category: str = "Other"
    brand: str | None = None
    colour: str | None = None
    quantity: int | None = None
    price: str | None = None
    expected_accessories: list[str] = []
    raw_lines: list[str] = []


class OrderExtractResponse(BaseModel):
    """Response returned after uploading an invoice for OCR extraction."""

    order_id: int
    filename: str
    file_size: int
    ocr_status: str
    ocr_confidence: float | None = None
    extracted: ExtractedOrderData | None = None
    message: str
