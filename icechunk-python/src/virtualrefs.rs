use std::sync::Arc;

use icechunk::{
    Store,
    format::{
        ChunkIndices,
        manifest::{Checksum, VirtualChunkLocation, VirtualChunkRef},
    },
    storage::ETag,
    store::SetVirtualRefsResult,
};
use itertools::Itertools as _;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyList, PyTuple},
};

use crate::errors::PyIcechunkStoreError;

/// Build `Vec<(ChunkIndices, VirtualChunkRef)>` from columnar Python data.
///
/// Must be called while holding the GIL (borrows `&str` from the Python list).
///
/// `etag_checksums`, when given, is parallel to `locations`: a non-empty entry
/// becomes that chunk's `ETag` checksum and an empty entry falls back to `checksum`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn build_vrefs_from_arrays(
    locations: &Bound<'_, PyList>,
    offsets: &[u64],
    lengths: &[u64],
    chunk_grid_shape: &[u32],
    arr_offset: Option<&[u32]>,
    checksum: Option<Checksum>,
    etag_checksums: Option<&Bound<'_, PyList>>,
    checksum_table: Option<(&[Checksum], &[u32])>,
) -> PyResult<Vec<(ChunkIndices, VirtualChunkRef)>> {
    let n = locations.len();

    if offsets.len() != n || lengths.len() != n {
        return Err(PyValueError::new_err(
            "locations, offsets, and lengths must have the same length",
        ));
    }

    if let Some(etags) = etag_checksums
        && etags.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "etag_checksums length ({}) != locations length ({n})",
            etags.len()
        )));
    }

    if let Some((table, ids)) = checksum_table {
        if ids.len() != n {
            return Err(PyValueError::new_err(format!(
                "checksum_ids length ({}) != locations length ({n})",
                ids.len()
            )));
        }
        if let Some(&bad) =
            ids.iter().find(|&&id| id != u32::MAX && id as usize >= table.len())
        {
            return Err(PyValueError::new_err(format!(
                "checksum_ids value {bad} out of range for {} checksums",
                table.len()
            )));
        }
    }

    let expected: usize = chunk_grid_shape.iter().map(|&x| x as usize).product();
    if expected != n {
        return Err(PyValueError::new_err(format!(
            "product of chunk_grid_shape ({expected}) != array length ({n})"
        )));
    }

    if let Some(offset) = arr_offset
        && offset.len() != chunk_grid_shape.len()
    {
        return Err(PyValueError::new_err(format!(
            "arr_offset length ({}) != chunk_grid_shape length ({})",
            offset.len(),
            chunk_grid_shape.len()
        )));
    }

    (0..n)
        .map(|i| {
            let loc_item = locations.get_item(i)?;
            let loc_str: &str = loc_item.extract()?;
            // Empty paths represent missing chunks — skip them.
            // We use empty strings rather than Option/None because callers
            // (e.g. VirtualiZarr) store paths in numpy StringDType arrays,
            // which can be passed via `.tolist()` directly. Using None would
            // require a Python loop to convert empty strings to None first.
            if loc_str.is_empty() {
                return Ok(None);
            }
            let location = VirtualChunkLocation::from_url(loc_str)
                .map_err(PyIcechunkStoreError::from)?;
            let indices = flat_to_nd_indices(i, chunk_grid_shape, arr_offset);
            let checksum = match etag_checksums {
                Some(etags) => {
                    let etag_item = etags.get_item(i)?;
                    let etag: &str = etag_item.extract()?;
                    if etag.is_empty() {
                        checksum.clone()
                    } else {
                        Some(Checksum::ETag(ETag(etag.to_string())))
                    }
                }
                None => match checksum_table {
                    Some((table, ids)) if ids[i] != u32::MAX => {
                        Some(table[ids[i] as usize].clone())
                    }
                    _ => checksum.clone(),
                },
            };
            let vref = VirtualChunkRef {
                location,
                offset: offsets[i],
                length: lengths[i],
                checksum,
            };
            Ok(Some((indices, vref)))
        })
        .filter_map(|r| r.transpose())
        .collect()
}

/// Normalize path and call `store.set_virtual_refs`.
pub(crate) async fn do_set_virtual_refs(
    store: Arc<Store>,
    array_path: String,
    validate_containers: bool,
    vrefs: Vec<(ChunkIndices, VirtualChunkRef)>,
) -> PyResult<SetVirtualRefsResult> {
    let path = crate::store::parse_array_path(array_path)?;
    store
        .set_virtual_refs(&path, validate_containers, vrefs)
        .await
        .map_err(|e| PyIcechunkStoreError::from(e).into())
}

/// Convert `SetVirtualRefsResult` to the Python return type.
pub(crate) fn vrefs_result_to_py(
    res: SetVirtualRefsResult,
) -> PyResult<Option<Vec<Py<PyTuple>>>> {
    match res {
        SetVirtualRefsResult::Done => Ok(None),
        SetVirtualRefsResult::FailedRefs(vec) => Python::attach(|py| {
            let res = vec
                .into_iter()
                .map(|ci| PyTuple::new(py, ci.0).map(|tup| tup.unbind()))
                .try_collect()?;
            Ok(Some(res))
        }),
    }
}

/// Convert flat index to N-dimensional chunk indices (C-order/row-major).
fn flat_to_nd_indices(
    flat: usize,
    shape: &[u32],
    offset: Option<&[u32]>,
) -> ChunkIndices {
    let ndim = shape.len();
    let mut indices = vec![0u32; ndim];
    let mut remainder = flat;
    for dim in (0..ndim).rev() {
        indices[dim] = (remainder % shape[dim] as usize) as u32;
        remainder /= shape[dim] as usize;
    }
    if let Some(off) = offset {
        for (idx, o) in indices.iter_mut().zip(off.iter()) {
            *idx += o;
        }
    }
    ChunkIndices(indices)
}
