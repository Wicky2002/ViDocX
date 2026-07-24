def normalize_bbox(bbox, page_width: float, page_height: float):
    """
    Scales a PDF-point-space bounding box [x0, y0, x1, y1] to a 0-1000 grid.

    Must be normalized against the PDF page's own point dimensions
    (page.rect.width/height), NOT the pixel dimensions of a rasterized
    image of that page -- those differ by whatever zoom factor was used
    to rasterize, which would silently shift every coordinate.
    """
    if page_width <= 0 or page_height <= 0:
        return [0, 0, 0, 0]

    return [
        int(1000 * (bbox[0] / page_width)),
        int(1000 * (bbox[1] / page_height)),
        int(1000 * (bbox[2] / page_width)),
        int(1000 * (bbox[3] / page_height)),
    ]
