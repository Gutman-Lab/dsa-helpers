"""Module for working with the girder client, or related to girder
documents, such as annotation documents.

Functions:
- login: Authenticate a girder client with the given credentials or
  interactively
- get_item_large_image_metadata: Get large image metadata for an item
- get_thumbnail: Get the thumbnail image by a specific magnification or
  shape
- get_region: Get image region from DSA
- get_element_contours: Get the contours of an element, regardless of
  the type
- get_roi_images: Get regions of interest (ROIs) as images from DSA
  annotations
- post_annotation: Post a new annotation to the DSA
- post_annotations_from_gdf: Post annotations from a GeoDataFrame
- remove_overlapping_annotations: Remove overlapping regions from
  elements
- upload_dir_to_dsa: Upload a local directory to a DSA item
- is_valid_color: Check if a string is a valid color string for DSA
  annotations.
- semantic_segmentation_annotation_metrics: Calculate metrics for
  semantic segmentation annotations.
- calculate_dice_from_annotations: Calculate the DICE score from two
  annotation documents.
- calculate_dice_components: Intersection and class areas from two
  annotation documents, including background from foreground unions.

"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING
import pickle, shutil, tempfile, re

import lazy_loader as lazy

from .gpd_utils import make_gpd_valid, remove_gdf_overlaps

cv = lazy.load("cv2")
girder_client = lazy.load("girder_client")
gpd = lazy.load("geopandas")
np = lazy.load("numpy")
pd = lazy.load("pandas")
shapely = lazy.load("shapely")

if TYPE_CHECKING:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from girder_client import GirderClient

STANDARD_MM_PER_PX = 0.0002519
STANDARD_MAG = 40


def get_item_large_image_metadata(gc: GirderClient, item_id: str) -> dict:
    """Get large image metadata for an item.

    Args:
        gc (girder_client.GirderClient): The authenticated girder client.
        item_id (str): The item id.

    Returns:
        dict: The metadata of the large image item.

    """
    return gc.get(f"item/{item_id}/tiles")


def get_thumbnail(
    gc: GirderClient,
    item_id: str,
    mag: float | None = None,
    width: int | None = None,
    height: int | None = None,
    fill: int | tuple = (255, 255, 255),
) -> np.ndarray:
    """Get the thumbnail image by a specific magnification or shape. If mag is
    not None, then width and height are ignored. Fill is only used when both
    width and height are provided, to return the thumbnail at the exact shape.
    DSA convention will fill the height of the image, centering the image and
    filling the top and bottom of the image equally.

    Args:
        gc (girder_client.GirderClient): The authenticated girder client.
        item_id (str): The item id.
        mag (float, optional): The magnification. Defaults to None.
        width (int, optional): The width of the thumbnail. Defaults to None.
        height (int, optional): The height of the thumbnail. Defaults to None.
        fill (int | tuple, optional): The fill color. Defaults to (255, 255, 255).

    Returns:
        np.ndarray: The thumbnail image.

    """
    get_url = f"item/{item_id}/tiles/"

    if mag is not None:
        get_url += f"region?magnification={mag}&encoding=pickle"
    else:
        # Instead use width and height.
        params = ["encoding=pickle"]

        if width is not None and height is not None:
            if isinstance(fill, (tuple, list)):
                if len(fill) == 3:
                    fill = f"rgb({fill[0]},{fill[1]},{fill[2]})"
                elif len(fill) == 4:
                    fill = f"rgba({fill[0]},{fill[1]},{fill[2]},{fill[3]})"

            params.extend(
                [f"width={width}", f"height={height}", f"fill={fill}"]
            )
        elif width is not None:
            params.append(f"width={width}")
        elif height is not None:
            params.append(f"height={height}")

        get_url += "thumbnail?" + "&".join(params)

    response = gc.get(get_url, jsonResp=False)

    return pickle.loads(response.content)


def get_region(
    gc: GirderClient,
    item_id: str,
    left: int,
    top: int,
    width: int,
    height: int,
    mag: float | None = None,
) -> np.ndarray:
    """Get image region from DSA. Note that the output image might not
    be in the shape (width, height) if left + width or top + height
    exceeds the image size.

    Args:
        gc (girder_client.GirderClient): The authenticated girder client.
        item_id (str): The item id.
        left (int): The left coordinate.
        top (int): The top coordinate.
        width (int): The width of the region.
        height (int): The height of the region.
        mag (float, optional): The magnification. Defaults to None which
            returns the image at the scan magnification.

    Returns:
        np.ndarray: The region of the image.

    """
    get_url = (
        f"item/{item_id}/tiles/region?left={left}&top={top}&regionWidth="
        f"{width}&regionHeight={height}&encoding=pickle"
    )

    if mag is not None:
        get_url += f"&magnification={mag}"

    response = gc.get(get_url, jsonResp=False)

    return pickle.loads(response.content)


def get_element_contours(element: dict) -> np.ndarray:
    """Get the contours of an element, regardless of the type.

    Args:
        element (dict): The element dictionary.

    Returns:
        np.ndarray: The contours of the element.

    """
    if element["type"] == "rectangle":
        return get_rectangle_element_coords(element)
    else:
        return None


def get_roi_images(
    gc: GirderClient,
    item_id: str,
    save_dir: str,
    roi_groups: str | list,
    doc_names: str | list | None = None,
    mag: float | None = None,
    rgb_pad: tuple[int, int, int] | None = None,
) -> pd.DataFrame:
    """Gets regions of interest (ROIs) as images from DSA annotations.

    Args:
        gc (girder_client.GirderClient): The authenticated girder client.
        item_id (str): The item id.
        save_dir (str): The directory to save the roi images.
        roi_groups (str | list): The roi group name or list of roi group names.
        doc_names (str | list, optional): List of documents to look for, if None
            then it looks at all documents. Defaults to None.
        mag (float, optional): The magnification to get the roi images. Defaults
            to None which returns the images at scan magnification.
        rgb_pad (tuple[int, int, int], optional): The RGB values to pad the image with.
            This only is used when the annotation is a rotated rectangle or a polygon.

    Returns:
        pd.DataFrame: The roi images metadata.

    """
    if isinstance(roi_groups, str):
        roi_groups = [roi_groups]

    if isinstance(doc_names, str):
        doc_names = [doc_names]

    # Convert to a comma separated string.
    roi_groups_str = ",".join(roi_groups)

    if doc_names is None:
        docs = gc.get(
            f"annotation?itemId={item_id}&text="
            f"{roi_groups_str}&limit=0&offset=0&sort=lowerName&sortdir=1"
        )
    else:
        docs = []

        for doc_name in doc_names:
            docs.extend(
                gc.get(
                    f"annotation?itemId={item_id}&text={roi_groups_str}&name={doc_name}&limit=0&offset=0&sort=lowerName&sortdir=1"
                )
            )

    # Create the location to save the images.
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Loop through each document.
    for doc in docs:
        # Get the full annotations.
        doc = gc.get(f"annotation/{doc['_id']}")

        # Get the elements.
        for element in doc.get("annotation", {}).get("elements", []):
            if element["group"] in roi_groups:
                # The annotations need to be handled based on type.
                contour = get_element_contours(element)

                # Get the minimum and maximum coordinates.
                xmin, ymin = contour.min(axis=0)
                xmax, ymax = contour.max(axis=0)
                w, h = xmax - xmin, ymax - ymin

                # Get the region of interest from the image.
                roi_image = get_region(gc, item_id, xmin, ymin, w, h, mag=mag)[
                    :, :, :3
                ]  # for now assuming images are RGB

                # Use pad if needed.
                if rgb_pad is not None:
                    roi_mask = np.ones((h, w), dtype=np.uint8)

                    # Draw the contours.
                    roi_mask = cv.drawContours(
                        roi_mask, [contour - (xmin, ymin)], -1, 0, cv.FILLED
                    )

                    roi_image[roi_mask == 1] = rgb_pad

                return roi_image, contour - (xmin, ymin)


def _rotate_point_list(point_list, rotation, center=(0, 0)):
    """Rotate a list of x, y points around a center location.
    Adapted from: https://github.com/DigitalSlideArchive/HistomicsTK/blob/master/histomicstk/annotations_and_masks/annotation_and_mask_utils.py
    INPUTS
    ------
    point_list : list
        list of x, y coordinates
    rotation : int or float
        rotation in radians
    center : list
        x, y location of center of rotation
    RETURN
    ------
    point_list_rotated : list
        list of x, y coordinates after rotation around center
    """
    point_list_rotated = []

    for point in point_list:
        cos, sin = np.cos(rotation), np.sin(rotation)
        x = point[0] - center[0]
        y = point[1] - center[1]

        point_list_rotated.append(
            (
                int(x * cos - y * sin + center[0]),
                int(x * sin + y * cos + center[1]),
            )
        )

    return point_list_rotated


def get_rectangle_element_coords(element: dict) -> np.ndarray:
    """Get the corner coordinate from a rectangle HistomicsUI element, can handle rotated elements.
    Adapted from: https://github.com/DigitalSlideArchive/HistomicsTK/blob/master/histomicstk/annotations_and_masks/annotation_and_mask_utils.py

    Args:
        element (dict): rectangle element from HistomicsUI annotation.

    Returns:
    corner_coords (np.ndarray): 4x2 array of corner coordinates of rectangle.

    """
    # element is a dict so prevent referencing
    element = deepcopy(element)

    # calculate the corner coordinates, assuming no rotation
    center_x, center_y = element["center"][:2]
    h, w = element["height"], element["width"]
    x_min = center_x - w // 2
    x_max = center_x + w // 2
    y_min = center_y - h // 2
    y_max = center_y + h // 2
    corner_coords = [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]

    # if there is rotation rotate
    if element["rotation"]:
        corner_coords = _rotate_point_list(
            corner_coords,
            rotation=element["rotation"],
            center=(center_x, center_y),
        )

    corner_coords = np.array(corner_coords, dtype=np.int32)

    return corner_coords


def login(
    api_url: str,
    login_or_email: str | None = None,
    password: str | None = None,
    api_key: str | None = None,
) -> GirderClient:
    """Authenticate a girder client with the given credentials or interactively
    if none is given.

    Args:
        api_url (str): The DSA girder API url.
        login_or_email (str | None): The login or email. Defaults to None.
        password (str | None): Password for login / email. Defaults to None.
        api_key (str | None): The api key to authenticate with. Defaults to None.

    Returns:
        girder_client.GirderClient: The authenticated girder client.

    """
    gc = girder_client.GirderClient(apiUrl=api_url)

    if api_key is None:
        if login_or_email is None:
            _ = gc.authenticate(interactive=True)
        elif password is None:
            _ = gc.authenticate(username=login_or_email, interactive=True)
        else:
            _ = gc.authenticate(username=login_or_email, password=password)
    else:
        _ = gc.authenticate(apiKey=api_key)

    return gc


def get_items(gc: GirderClient, parend_id: str) -> list[dict]:
    """Get the items in a parent location recursively.

    Args:
        gc (girder_client.GirderClient): The authenticated girder client.
        parend_id (str): The parent id to start the search (folder / collection).

    Returns:
        list[dict]: The list of items.

    """
    params = {
        "type": "folder",
        "limit": 0,
        "offset": 0,
        "sort": "_id",
        "sortdir": 1,
    }

    request_url = f"resource/{parend_id}/items"

    try:
        items = gc.get(request_url, parameters=params)
    except girder_client.HttpError:
        params["type"] = "collection"

        items = gc.get(request_url, parameters=params)

    return items


def get_roi_with_yolo_labels_from_single_doc(
    gc: GirderClient,
    ann_doc: dict,
    roi_element_group: str,
    group_map: dict[str, int],
    mag: float | None = None,
    rgb_fill: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, str]:
    """Get the ROI image with the YOLO labels given a DSA annotation document.

    Args:
        gc (girder_client.GirderClient): Authenticated girder client.
        ann_doc (dict): Annotation document metadata.
        roi_element_group (str): The group name of the ROI element.
        group_map (dict[str, int]): Mapping of group names to group IDs.
        mag (float, optional): The magnification to use for the ROI. Defaults to
            None which uses the default magnification.
        rgb_fill (tuple[int, int, int], optional): The RGB color to fill the ROI
            with. Defaults to (114, 114, 114).

    Returns:
        tuple[np.ndarray, str]: The ROI image and YOLO labels data as string.

    Raises:
        ValueError: If multiple ROI elements are found in the document.
        ValueError: If ROI element type is not polyline.

    """
    roi_element = None
    box_elements = []

    # Loop through all elements in the annotation document.
    for element in ann_doc.get("annotation", {}).get("elements", []):
        if element.get("group") == roi_element_group:
            # Append the ROI element, there can't more than one.
            if roi_element is not None:
                raise ValueError(
                    "Multiple ROI elements found in the document."
                )

            roi_element = element
        elif element.get("group") in group_map:
            # Append the box elements.
            box_elements.append(element)

    # Get the large image metadata.
    large_image_metadata = get_item_large_image_metadata(gc, ann_doc["itemId"])
    scan_mag = large_image_metadata["magnification"]

    # Specify magnification to use.
    if mag is None:
        mag = scan_mag

    # Calculate the factor to convert from scan mag to desired mag.
    sf = mag / scan_mag

    # Get the ROI image.
    if roi_element.get("type") == "polyline":
        # Grab the smallest bounding box.
        points = np.array(roi_element["points"])[:, :2]  # remove z-axis
        roi_x1, roi_y1 = points.min(axis=0)
        roi_x2, roi_y2 = points.max(axis=0)

        img = get_region(
            gc,
            ann_doc["itemId"],
            roi_x1,
            roi_y1,
            roi_x2 - roi_x1,
            roi_y2 - roi_y1,
            mag=mag,
        )[
            :, :, :3
        ]  # make sure it is RGB

        # Shift the points to be relative to smallest bounding box.
        points -= [roi_x1, roi_y1]

        # Create a mask and draw the ROI filled on it (handles rotated ROIs).
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        mask = cv.drawContours(
            mask, [(points * sf).astype(np.int32)], 0, 1, cv.FILLED
        )

        # Gray out regions outside of ROI.
        img[np.where(mask == 0)] = rgb_fill
    else:
        raise ValueError("Only polyline ROIs are supported.")

    roi_h, roi_w = img.shape[:2]

    # Convert the box elements into YOLO format.
    labels_data = ""

    for element in box_elements:
        if element.get("group") in group_map:
            if element.get("type") != "rectangle":
                print(
                    f"Skipping element: {element.get('type')} not supported."
                )
                continue

            group_id = group_map[element.get("group")]

            # Get the center of box and shift to be relative to ROI.
            x_center, y_center = (
                np.array(element["center"])[:2] - [roi_x1, roi_y1]
            ) * sf

            # Normalize the coordinates.
            x_center /= roi_w
            y_center /= roi_h

            # Scale the box width and height and then normalize.
            width, height = (
                element["width"] * sf / roi_w,
                element["height"] * sf / roi_h,
            )

            labels_data += f"{group_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
        else:
            print(
                f"Skipping element: group {element.get('group')} not found in group map."
            )

    # Return the ROI image and labels data.
    return img, labels_data.strip()


def post_annotations_from_gdf(
    gc: GirderClient,
    item_id: str,
    doc_name: str,
    gdf: gpd.GeoDataFrame,
    idx_config: dict,
    add_attr: dict | None = None,
) -> dict:
    """Post annotations from a GeoDataFrame to the DSA.

    Args:
        gc (girder_client.GirderClient): Girder client.
        item_id (str): DSA item id, annotation posted to this item.
        doc_name (str): Name new annotation document will have.
        gdf (GeoDataFrame): The GeoDataFrame with the polygons, includes
            label column.
        idx_config (dict): For each label in the GeoDataFrame, the
            configuration for the DSA annotation. Include "label",
            "fillColor", "lineColor", "lineWidth", and "group".
        add_attr (dict | None, optional): Additional attributes to add
            to the annotation. Defaults to None. Should include "modelId"
            and "modelName" if applicable.

    Returns:
        dict: The response from the DSA.

    """
    if add_attr is None:
        add_attr = {}

    elements = []

    # This step makes sure that each row contains a single polygon.
    # Multi-polygons will be exploded into multiple rows.
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)

    # Process the dataframe.
    for _, r in gdf.iterrows():
        label = r["label"]
        poly = r["geometry"]

        exterior_poly = list(poly.exterior.coords)
        interior_polys = [list(interior.coords) for interior in poly.interiors]

        points = [[int(xy[0]), int(xy[1]), 0] for xy in exterior_poly]

        if len(points) == 0:
            continue

        holes = []

        for interior_poly in interior_polys:
            hole = [[int(xy[0]), int(xy[1]), 0] for xy in interior_poly]
            holes.append(hole)

        element = {
            "points": points,
            "fillColor": idx_config[label]["fillColor"],
            "lineColor": idx_config[label]["lineColor"],
            "type": "polyline",
            "lineWidth": 2,
            "closed": True,
            "label": {"value": idx_config[label]["label"]},
            "group": idx_config[label]["group"],
        }

        add_params = {}

        if len(holes):
            element["holes"] = holes

        elements.append(element)

    response = gc.post(
        "annotation",
        parameters={
            "itemId": item_id
        },  # "modelId": model_id, "modelName": model_name
        json={
            "name": doc_name,
            "description": "",
            "elements": elements,
            "attributes": add_attr,
            # **add_attr,
        },
    )

    return response


def get_thumbnail_with_mask(
    gc: GirderClient,
    item_id: str,
    mag: float,
    doc_name: str,
    label2id: dict,
    background_label: int = 0,
):
    """Get the thumbnail (i.e. low resolution image) and a label mask
    drawn from annotation documents for an item.

    Args:
        gc (girder_client.GirderClient): The Girder client to use.
        item_id (str): The item id of the image to get the thumbnail
            and mask from.
        mag (float): The magnification to get the thumbnail at.
        doc_name (str): The name of the annotation document(s) to use.
        label2id (dict): A dictionary mapping the label names to ids,
            for generating the mask.
        background_label (int, optional): The label to use for the
            background. Defaults to 0.

    Returns:
        tuple: A tuple containing the thumbnail image and the mask.

    """
    # Get the thumbnail of the image.
    thumbnail = get_thumbnail(gc, item_id, mag=mag)[:, :, :3]

    # Get the width and h eight of the thumbnail.
    h, w = thumbnail.shape[:2]

    # Get the item large image metadata to get its scan magnification.
    large_image_metadata = gc.get(f"item/{item_id}/tiles")
    scan_mag = large_image_metadata["magnification"]

    # Calculate a scale factor to go from full scale coordinates to thumbnail ones.
    sf = mag / scan_mag

    # Create a blank background mask.
    mask = np.ones((h, w), dtype=np.uint8) * background_label

    # Get annotation metadata for docs of interest.
    for ann_doc in gc.get(
        f"annotation",
        parameters={"itemId": item_id, "name": doc_name, "limit": 0},
    ):
        # Get the full annotation document.
        doc = gc.get(f"annotation/{ann_doc['_id']}")

        # Get the elements.
        for element in doc.get("annotation", {}).get("elements", []):
            # Check if the label of the element is in the label2id dictionary.
            if element.get("label", {}).get("value") not in label2id:
                continue

            label = element["label"]["value"]

            # Create a mask for this element as background.
            element_mask = np.ones((h, w), dtype=np.uint8) * background_label

            if element["type"] == "polyline":
                points = (np.array(element["points"])[:, :2] * sf).astype(int)

                holes = []

                for hole in element.get("holes", []):
                    holes.append((np.array(hole)[:, :2] * sf).astype(int))
            elif element["rectangle"]:
                # Format the rectangle as a polyline.
                points = (get_rectangle_element_coords(element) * sf).astype(
                    int
                )

            # Draw the points on the mask with 1.
            element_mask = cv.drawContours(
                element_mask, [points], -1, 1, cv.FILLED
            )

            if len(holes):
                # Draw the holes on the mask with 0.
                element_mask = cv.drawContours(
                    element_mask, holes, -1, 0, cv.FILLED
                )

            # Specify the label of the elements on the thumbnail mask.
            mask[element_mask == 1] = label2id[label]

    # Return the thumbnail and the mask.
    return thumbnail, mask


def remove_overlapping_annotations(
    annotation: dict,
    group_order: list[str],
    max_coords: tuple[int, int] | None = None,
) -> dict:
    """Remove overlapping regions from elements.

    annotation (dict): The annotation key from a DSA annotation
        document.
    group_order (list[str]): The order of groups to process. Groups
        earlier in the list will take precedence over those later when
        removing overlapping regions. Groups in the document that are
        not in the list will be kept as is.
    max_coords (tuple[int, int], optional): The maximum coordinates in
        the width and height dimension. If annotation element
        coordinates are larger than this, they will be clipped to the
        maximum coordinate. If None is passed then no clipping will be
        performed. Defaults to None.

    Returns:
        dict: The modified annotation document.

    """
    # Check if the elements key is present.
    if "elements" not in annotation:
        print("No elements key found in annotation.")

    elements = annotation.get("elements", [])

    new_elements = []
    elements_to_process = []

    # Loop through the elements.
    for element in elements:
        # Pop the id key.
        _ = element.pop("id", None)

        # Check if group is in the group order.
        if element.get("group") in group_order:
            # Process the element.
            if element.get("type") == "polyline":
                points = element.pop("points")

                # Convert the points to a x, y numpy array.
                points = np.array(
                    [[p[0], p[1]] for p in points], dtype=np.float32
                )

                # Add holes to the polygon if they exists.
                if "holes" in element and len(element["holes"]):
                    # Remove the holes key.
                    holes = element.pop("holes")

                    # Convert them to numpy array.
                    holes = [
                        np.array(
                            [[p[0], p[1]] for p in hole], dtype=np.float32
                        )
                        for hole in holes
                    ]
                else:
                    holes = None

                # Add the points as a geometry object.
                element["geometry"] = shapely.geometry.Polygon(
                    points, holes=holes
                )

                # Add the points to the elements to process.
                elements_to_process.append(element)
            elif element.get("type") == "rectangle":
                # For ease of use, convert the rectangle to a polyline.
                coords = get_rectangle_element_coords(element)
                element["geometry"] = shapely.geometry.Polygon(coords)
                element["type"] = "polyline"

                # Remove the keys that are no longer needed.
                _ = element.pop("rotation", None)
                _ = element.pop("width", None)
                _ = element.pop("height", None)
                _ = element.pop("center", None)

                # Add the points to the elements to process.
                elements_to_process.append(element)
            else:
                # Keep the element as is.
                new_elements.append(element)
        else:
            # Keep the element as is.
            new_elements.append(element)

    # Convert the elements to process into a GeoDataFrame.
    if len(elements_to_process):
        gdf = gpd.GeoDataFrame(elements_to_process)

        if max_coords is not None:
            # Create a bounding box polygon.
            bbox = shapely.geometry.box(0, 0, max_coords[0], max_coords[1])

            # Clip the polygons to the bounding box.
            gdf = gdf.clip(bbox)

            # This could have created multiple polygons, explode them.
            gdf = gdf.explode(index_parts=False).reset_index(drop=True)

        # Map by the groups.
        group_map = {group: i for i, group in enumerate(group_order)}

        # Add the order column, set by the group map.
        gdf["order"] = gdf["group"].map(group_map)

        # Remove the overlapping polygons.
        gdf = remove_gdf_overlaps(gdf, "order")

        # Convert the GeoDataFrame back to a list of dictionaries.
        elements_to_process = gdf.to_dict(orient="records")

        # Add the elements back to the list.
        for element in elements_to_process:
            # Convert the geometry back to the original format.
            del element["order"]
            geometry = element.pop("geometry")

            # If the object ended up being a line, skipt it.
            if isinstance(geometry, shapely.geometry.LineString):
                continue

            exterior_poly = list(geometry.exterior.coords)
            interior_polys = [
                list(interior.coords) for interior in geometry.interiors
            ]

            points = [[int(xy[0]), int(xy[1]), 0] for xy in exterior_poly]

            if len(points) == 0:
                continue

            holes = []

            for interior_poly in interior_polys:
                hole = [[int(xy[0]), int(xy[1]), 0] for xy in interior_poly]
                holes.append(hole)

            element["points"] = points
            element["holes"] = holes

            new_elements.append(element)

    annotation["elements"] = new_elements

    # Return the annotation.
    return annotation


def post_annotation(gc: GirderClient, item_id: str, annotation: dict) -> dict:
    """Post a new annotation to the DSA.

    Args:
        gc (girder_client.GirderClient): The authenticated girder
            client.
        item_id (str): The item id to post the annotation to.
        annotation (dict): The annotation dictionary post, it should
            include only the "name", "description", and "elements" keys.

    Returns:
        dict: The response from the DSA.

    Raises:
        ValueError: If the annotation dictionary does not include the
            "name" or "elements" keys.
        ValueError: If the annotation dictionary includes any keys other
            than "name", "description", "attributes", "display", and
            "elements".

    """
    if "name" not in annotation or "elements" not in annotation:
        raise ValueError("Annotation must include 'name' and 'elements' keys.")

    if "description" not in annotation:
        annotation["description"] = ""

    for k in annotation.keys():
        if k not in [
            "name",
            "description",
            "attributes",
            "display",
            "elements",
        ]:
            raise ValueError(
                f'Annotation key "{k}" is not allowed. Only "name", "description", "attributes", "display", and "elements" are allowed.'
            )

    return gc.post(
        "/annotation",
        parameters={"itemId": item_id},
        json=annotation,
    )


def upload_dir_to_dsa(
    gc: GirderClient,
    checkpoint_dir: str,
    item_id: str,
):
    """Upload a local directory to a DSA item.

    Args:
        gc (girder_client.GirderClient): The girder client.
        checkpoint_dir (str): The path to the local directory to upload.
        item_id (str): The ID of the DSA item to upload the directory to.

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)

        # Zip the directory.
        shutil.make_archive(temp_dir / "checkpoint", "zip", checkpoint_dir)

        # Upload the zip file to the DSA item.
        _ = gc.uploadFileToItem(
            item_id,
            str(temp_dir / "checkpoint.zip"),
        )


def is_valid_color(color_string: str) -> bool:
    """Check if a string is a valid color string for DSA annotations.

    Args:
        color_string (str): The color string to check.

    Returns:
        bool: True if the color string is valid, False otherwise.

    """
    # Separate patterns for RGB and RGBA
    rgb_pattern = r"^rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$"
    rgba_pattern = r"^rgba\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*([01]\.?\d*)\s*\)$"

    def is_valid_rgb(color_string):
        match = re.match(rgb_pattern, color_string)
        if not match:
            return False

        # Extract the captured groups (the numbers)
        r, g, b = map(int, match.groups())

        # Validate the ranges
        return 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255

    def is_valid_rgba(color_string):
        match = re.match(rgba_pattern, color_string)
        if not match:
            return False

        # Extract the captured groups
        r, g, b, a = match.groups()

        # Convert to numbers
        r, g, b = map(int, [r, g, b])
        a = float(a)

        # Validate RGB values (0-255)
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            return False

        # Validate alpha (0-1)
        if not (0 <= a <= 1):
            return False

        return True

    if is_valid_rgb(color_string):
        return True
    if is_valid_rgba(color_string):
        return True
    return False


def semantic_segmentation_annotation_metrics(
    gc: GirderClient,
    item_id: str,
    gt_ann_docname: str,
    inf_ann_docname: str,
    ignore_groups: None | list[str] = None,
    include_groups: None | list[str] = None,
    gt_label_to_col: bool = False,
    inf_label_to_col: bool = False,
) -> dict:
    """
    Calculate the metrics for the test dataset for a given annotation
    document name.

    Args:
        gc (girder_client.GirderClient): Authenticated girder client.
        item_id (str): The item id of the WSI.
        gt_ann_docname (str): The name of the ground truth annotation
            document.
        inf_ann_docname (str): The name of the inference annotation
            document.
        ignore_groups (list[str] | None, optional): A list of groups to
            ignore. Defaults to None.
        include_groups (list[str] | None, optional): A list of groups to
            include. Defaults to None.
        gt_label_to_col (bool, optional): Whether to convert the ground
            truth label column to the group column. Defaults to False.
        inf_label_to_col (bool, optional): Whether to convert the
            inference label column to the group column. Defaults to
            False.

    Raises:
        ValueError: If multiple annotation documents of the same name
            are found.
        ValueError: If no annotation document of the given name is
            found.

    Returns:
        dict: A dictionary containing the metrics.

    """
    # Get the annotation documents.
    ann_docs = gc.get(
        "annotation",
        parameters={"itemId": item_id, "name": gt_ann_docname, "limit": 0},
    )

    if len(ann_docs) > 1:
        raise ValueError(
            f"Multiple annotation documents of name {gt_ann_docname} found. Unsure which to use."
        )
    elif len(ann_docs):
        # Get the full annotation document in geojson format.
        gt_ann_doc = gc.get(f"annotation/{ann_docs[0]['_id']}/geojson")
    else:
        raise ValueError(
            f"No annotation document of name {gt_ann_docname} found."
        )

    ann_docs = gc.get(
        "annotation",
        parameters={"itemId": item_id, "name": inf_ann_docname, "limit": 0},
    )

    if len(ann_docs) > 1:
        raise ValueError(
            f"Multiple annotation documents of name {inf_ann_docname} found. Unsure which to use."
        )
    elif len(ann_docs):
        # Get the full annotation document in geojson format.
        inf_ann_doc = gc.get(f"annotation/{ann_docs[0]['_id']}/geojson")
    else:
        raise ValueError(
            f"No annotation document of name {inf_ann_docname} found."
        )

    # Convert the geojson to a geopandas dataframe.
    gt_gdf = gpd.GeoDataFrame.from_features(gt_ann_doc["features"])
    inf_gdf = gpd.GeoDataFrame.from_features(inf_ann_doc["features"])

    # Convert the label to a column if requested.
    if gt_label_to_col:
        gt_gdf["group"] = gt_gdf["label"].apply(
            lambda x: x.get("value", "") if isinstance(x, dict) else x
        )

    if inf_label_to_col:
        inf_gdf["group"] = inf_gdf["label"].apply(
            lambda x: x.get("value", "") if isinstance(x, dict) else x
        )

    if ignore_groups is not None and len(ignore_groups) == 0:
        ignore_groups = None

    if include_groups is not None and len(include_groups) == 0:
        include_groups = None

    if ignore_groups is not None:
        # Get a dataframe of ignore ground truth.
        ignore_gdf = gt_gdf[gt_gdf["group"].isin(ignore_groups)]

    if include_groups is None:
        # Get the unique groups in the ground truth.
        include_groups = gt_gdf["group"].unique().tolist()

    # Filter to only include the groups of interest.
    gt_gdf = gt_gdf[gt_gdf["group"].isin(include_groups)]
    inf_gdf = inf_gdf[inf_gdf["group"].isin(include_groups)]

    # Subtract the ignore ground truth from the inference.
    if ignore_groups is not None:
        inf_gdf = gpd.overlay(
            inf_gdf, ignore_gdf, how="difference", keep_geom_type=False
        )

    # Turns the gdfs into a single row per group, as multipolygons as needed.
    gt_gdf = gt_gdf.dissolve(by="group", as_index=False)

    if any(inf_gdf.is_valid == False):
        inf_gdf["geometry"] = inf_gdf["geometry"].make_valid()

    inf_gdf = inf_gdf.dissolve(by="group", as_index=False)

    # Iterate through each label.
    dice_scores = []
    class_weights = []

    for label in include_groups:
        # Filter each gdf to only include the label.
        gt_gdf_label = gt_gdf[gt_gdf["group"] == label]["geometry"]
        inf_gdf_label = inf_gdf[inf_gdf["group"] == label]["geometry"]

        if len(gt_gdf_label) == 0 or len(inf_gdf_label) == 0:
            intersection = 0
        else:
            intersection = gt_gdf_label.intersection(inf_gdf_label).area.sum()

        # Calculate the sum of the areas.
        gt_area = gt_gdf_label.area.sum()
        class_weights.append(gt_area)
        sum_of_areas = gt_area + inf_gdf_label.area.sum()

        if sum_of_areas:
            dice_scores.append(float(2 * intersection / sum_of_areas))
        else:
            dice_scores.append(1)

    dice_scores = np.array(dice_scores)
    class_weights = np.array(class_weights)

    # Calculate the weighted mean of the dice scores.
    weighted_mean_dice = np.sum(dice_scores * class_weights) / np.sum(
        class_weights
    )

    metrics = {"per_class_dice": {}}
    for label, dice_score in zip(include_groups, dice_scores):
        metrics["per_class_dice"][label] = float(dice_score)

    metrics["weighted_mean_dice"] = float(weighted_mean_dice)

    return metrics


def _exclude_ignore_area(
    gdf: gpd.GeoDataFrame, ignore_geom
) -> gpd.GeoDataFrame:
    """Remove ignore geometry, keeping one polygonal row per label."""
    if len(gdf) == 0 or ignore_geom is None or ignore_geom.is_empty:
        return gdf

    gdf = gdf.copy()
    gdf["geometry"] = gdf.geometry.difference(ignore_geom)
    # Drop holes that were erased completely. Check emptiness before
    # missingness so empty polygons do not trip GeoSeries.notna.
    gdf = gdf[~gdf.geometry.is_empty]
    gdf = gdf[gdf.geometry.notna()]
    if len(gdf) == 0:
        return gdf

    gdf = make_gpd_valid(gdf)
    if len(gdf) == 0:
        return gdf

    return gdf.dissolve(by="label", as_index=False)


def calculate_dice_from_annotations(
    gt_ann_doc: dict,
    inf_ann_doc: dict,
    classes: list[str],
    ignore_class: str | None = None,
) -> tuple[dict, float]:
    """
    Calculate the DICE score between two annotation documents.

    Args:
        gt_ann_doc (dict): The ground truth annotation document, in
            geojson format.
        inf_ann_doc (dict): The inference annotation document, in
            geojson format.
        classes (list[str]): Classes to calculate dice scores for.
        ignore_class (str | None, optional): Ground-truth label whose
            area is excluded from the Dice calculation. That area is
            removed from both the ground truth and the inference
            geometries, so it is left out of the intersection and out
            of both class areas. Per-class scores and the
            area-weighted mean both use the remaining ground-truth
            area. The weighted mean is NaN when no ground-truth area
            remains. Defaults to None.

    Raises:
        ValueError: If ignore_class is also in classes.

    Returns:
        dict: A dictionary containing the DICE scores for each class.
        float: The weighted mean DICE score, weighted by the amount of
            area of each class in the ground truth.

    """
    if ignore_class is not None and ignore_class in classes:
        raise ValueError(
            f"ignore_class {ignore_class!r} cannot also be in classes."
        )

    gt_gdf = gpd.GeoDataFrame.from_features(gt_ann_doc["features"])
    inf_gdf = gpd.GeoDataFrame.from_features(inf_ann_doc["features"])

    gt_gdf["label"] = gt_gdf["label"].apply(lambda x: x["value"])
    inf_gdf["label"] = inf_gdf["label"].apply(lambda x: x["value"])

    # Capture ignore area before class filtering. This label is not in
    # `classes`.
    ignore_geom = None
    if ignore_class is not None:
        ignore_gdf = gt_gdf[gt_gdf["label"] == ignore_class].copy()
        ignore_gdf = make_gpd_valid(ignore_gdf)
        if len(ignore_gdf):
            ignore_geom = shapely.ops.unary_union(ignore_gdf.geometry)

    gt_gdf = gt_gdf[gt_gdf["label"].isin(classes)]
    inf_gdf = inf_gdf[inf_gdf["label"].isin(classes)]

    gt_gdf = make_gpd_valid(gt_gdf)
    inf_gdf = make_gpd_valid(inf_gdf)

    # Turns the gdfs into a single row per group, as multipolygons as needed.
    gt_gdf = gt_gdf.dissolve(by="label", as_index=False)
    inf_gdf = inf_gdf.dissolve(by="label", as_index=False)

    if ignore_geom is not None and not ignore_geom.is_empty:
        gt_gdf = _exclude_ignore_area(gt_gdf, ignore_geom)
        inf_gdf = _exclude_ignore_area(inf_gdf, ignore_geom)

    # Iterate through each group.
    dice_scores = []
    class_weights = []

    for cls in classes:
        gt_gdf_group = gt_gdf[gt_gdf["label"] == cls]["geometry"].reset_index(
            drop=True
        )
        inf_gdf_group = inf_gdf[inf_gdf["label"] == cls][
            "geometry"
        ].reset_index(drop=True)

        if len(gt_gdf_group) == 0 or len(inf_gdf_group) == 0:
            intersection = 0
        else:
            intersection = gt_gdf_group.intersection(inf_gdf_group).area.sum()

        gt_area = gt_gdf_group.area.sum()
        class_weights.append(gt_area)

        sum_of_areas = gt_area + inf_gdf_group.area.sum()

        if sum_of_areas:
            dice_scores.append(float(2 * intersection / sum_of_areas))
        else:
            dice_scores.append(1)

    dice_scores = np.array(dice_scores)
    class_weights = np.array(class_weights)

    # Calculate the weighted mean of the dice scores.
    total_weight = np.sum(class_weights)
    if total_weight:
        weighted_mean_dice = (
            np.sum(dice_scores * class_weights) / total_weight
        )
    else:
        weighted_mean_dice = np.nan

    dice_scores = {
        cls: float(score) for cls, score in zip(classes, dice_scores)
    }

    return dice_scores, float(weighted_mean_dice)


def _labeled_annotation_gdf(ann_doc: dict) -> gpd.GeoDataFrame:
    """GeoDataFrame of annotation polygons with a string label column."""
    features = ann_doc.get("features") or []
    if not features:
        return gpd.GeoDataFrame(
            {"label": []},
            geometry=gpd.GeoSeries([], dtype="geometry"),
        )

    gdf = gpd.GeoDataFrame.from_features(features)
    gdf["label"] = gdf["label"].apply(lambda x: x["value"])
    return gdf


def _ignore_geometry(gdf: gpd.GeoDataFrame, ignore_class: str):
    """Union of ground-truth polygons labeled ``ignore_class``."""
    ignore_gdf = gdf[gdf["label"] == ignore_class]
    if len(ignore_gdf) == 0:
        return None

    ignore_gdf = make_gpd_valid(ignore_gdf)
    if len(ignore_gdf) == 0:
        return None

    return shapely.ops.unary_union(ignore_gdf.geometry)


def _foreground_gdf(
    gdf: gpd.GeoDataFrame, classes: list[str], ignore_geom
) -> gpd.GeoDataFrame:
    """One valid polygonal row per requested class, ignore area removed."""
    gdf = gdf[gdf["label"].isin(classes)]
    if len(gdf) == 0:
        return gdf

    gdf = make_gpd_valid(gdf)
    if len(gdf) == 0:
        return gdf

    gdf = gdf.dissolve(by="label", as_index=False)
    if ignore_geom is not None and not ignore_geom.is_empty:
        gdf = _exclude_ignore_area(gdf, ignore_geom)
    return gdf


def _label_geometry(gdf: gpd.GeoDataFrame, label: str):
    """Dissolved geometry for one label, or None when that label is absent."""
    if len(gdf) == 0:
        return None

    rows = gdf[gdf["label"] == label]
    if len(rows) == 0:
        return None

    geom = shapely.ops.unary_union(rows.geometry.to_list())
    if geom is None or geom.is_empty:
        return None
    return geom


def _area(geom) -> float:
    if geom is None or geom.is_empty:
        return 0.0
    return float(geom.area)


def _intersection_area(left, right) -> float:
    if left is None or right is None or left.is_empty or right.is_empty:
        return 0.0
    return float(left.intersection(right).area)


def _area_components(
    intersection: float, gt_area: float, inf_area: float
) -> dict[str, float]:
    return {
        "intersection": float(intersection),
        "gt_area": float(gt_area),
        "inf_area": float(inf_area),
    }


def _foreground_union(gdf: gpd.GeoDataFrame):
    """Union of the foreground polygons, or None when there are none."""
    if len(gdf) == 0:
        return None

    union = shapely.ops.unary_union(gdf.geometry.to_list())
    if union is None or union.is_empty:
        return None
    return union


def calculate_dice_components(
    gt_ann_doc: dict,
    inf_ann_doc: dict,
    classes: list[str],
    background: bool = False,
    image_shape: tuple[int, int] | None = None,
    ignore_class: str = "ignore",
) -> dict[str, dict[str, float]]:
    """Intersection and class areas for two annotation documents.

    Each returned class has ``intersection``, ``gt_area``, and
    ``inf_area``. Background, when requested, has those same three
    areas. This function returns those areas only.

    Ground-truth polygons labeled ``ignore_class`` are removed from
    both documents before any area is measured. Those pixels are left
    out of every intersection, ground-truth area, and predicted area,
    including background. ``ignore_class`` cannot also be in
    ``classes``. Polygons with any other label are dropped.

    Polygons are in slide-pixel coordinates, origin at the top-left,
    and lie on the slide. Areas are the polygon areas after ignore
    removal.

    With ``background=True``, ``image_shape`` is ``(width, height)``
    of that slide. Background is the slide area that no foreground
    class covers. Foreground is the union of polygons whose labels
    are in ``classes``. Let ``A`` be ``width * height`` minus the
    ignore area, ``G`` the ground-truth foreground union, and ``P``
    the predicted foreground union. Background is:

        gt_area = A - |G|
        inf_area = A - |P|
        intersection = A - |G ∪ P|

    Those areas come from the foreground unions. The complement
    polygon is never built.

    Args:
        gt_ann_doc (dict): Ground truth annotation document, GeoJSON.
        inf_ann_doc (dict): Inference annotation document, GeoJSON.
        classes (list[str]): Foreground classes to measure.
        background (bool, optional): Include a ``"background"`` entry.
            Defaults to False.
        image_shape (tuple[int, int] | None, optional): ``(width,
            height)`` of the slide. Required when ``background`` is
            True.
        ignore_class (str, optional): Ground-truth label excluded from
            every area. Defaults to ``"ignore"``.

    Raises:
        ValueError: If ``ignore_class`` is in ``classes``, if
            ``background`` is True while ``"background"`` is also in
            ``classes``, or if ``background`` is True without a
            positive ``image_shape``.

    Returns:
        dict[str, dict[str, float]]: One entry per class, in the given
            order, then ``"background"`` when requested.

    """
    if ignore_class in classes:
        raise ValueError(
            f"ignore_class {ignore_class!r} cannot also be in classes."
        )
    if background and "background" in classes:
        raise ValueError(
            "background=True adds a 'background' entry computed from "
            "the foreground unions. Remove 'background' from classes."
        )

    slide_area = None
    if background:
        if image_shape is None or len(image_shape) != 2:
            raise ValueError(
                "image_shape=(width, height) is required when "
                "background=True."
            )
        width, height = (float(image_shape[0]), float(image_shape[1]))
        if width <= 0 or height <= 0:
            raise ValueError(
                "image_shape width and height must be positive, "
                f"got {image_shape}."
            )
        slide_area = width * height

    gt_gdf = _labeled_annotation_gdf(gt_ann_doc)
    inf_gdf = _labeled_annotation_gdf(inf_ann_doc)
    ignore_geom = _ignore_geometry(gt_gdf, ignore_class)
    gt_gdf = _foreground_gdf(gt_gdf, classes, ignore_geom)
    inf_gdf = _foreground_gdf(inf_gdf, classes, ignore_geom)

    components = {}
    for label in classes:
        gt_geom = _label_geometry(gt_gdf, label)
        inf_geom = _label_geometry(inf_gdf, label)
        components[label] = _area_components(
            _intersection_area(gt_geom, inf_geom),
            _area(gt_geom),
            _area(inf_geom),
        )

    if not background:
        return components

    valid_area = slide_area
    if ignore_geom is not None and not ignore_geom.is_empty:
        valid_area -= _area(ignore_geom)

    gt_union = _foreground_union(gt_gdf)
    inf_union = _foreground_union(inf_gdf)
    covered = [geom for geom in (gt_union, inf_union) if geom is not None]
    if not covered:
        union_area = 0.0
    elif len(covered) == 1:
        union_area = _area(covered[0])
    else:
        union_area = _area(shapely.ops.unary_union(covered))

    def _background_area(remainder: float) -> float:
        remainder = float(remainder)
        if remainder < 0.0 and remainder > -1e-6:
            return 0.0
        return remainder

    components["background"] = _area_components(
        _background_area(valid_area - union_area),
        _background_area(valid_area - _area(gt_union)),
        _background_area(valid_area - _area(inf_union)),
    )
    return components


def get_mag_and_mm_px(
    ts_metadata: dict, mag: float | None = None, mm_px: float | None = None
) -> tuple[float, float]:
    """Get the magnification and micrometers per pixel from the tile source metadata.

    Args:
        ts_metadata: Metadata from the tile source.

    """
    # Calculate the mm per pixel to use.
    if mm_px is None and mag is None:
        print("mm_px and mag were not specified, using scan resolution.")
        mag_x = STANDARD_MAG * STANDARD_MM_PER_PX / ts_metadata["mm_x"]
        mag_y = STANDARD_MAG * STANDARD_MM_PER_PX / ts_metadata["mm_y"]
        mm_x = ts_metadata["mm_x"]
        mm_y = ts_metadata["mm_y"]
    elif mm_px is None:
        # Calculate the mm per pixel.
        mm_x = STANDARD_MAG * STANDARD_MM_PER_PX / mag
        mm_y = mm_x
        mag_x = mag_y = mag
    else:
        # Calculate the magnification.
        mag_x = STANDARD_MAG * STANDARD_MM_PER_PX / mm_px
        mag_y = mag_x
        mm_x = mm_y = mm_px

    # Scale factor, multiply to go from scan magnification to desired mag.
    sf_x = ts_metadata["mm_x"] / mm_x
    sf_y = ts_metadata["mm_y"] / mm_y

    return (mag_x, mag_y), (mm_x, mm_y), (sf_x, sf_y)
