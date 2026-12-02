# Copyright 2024 The JAX SC Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Low-level JAX primitives for SparseCore."""

from jax_tpu_embedding.spax.primitives.bounded_shape import BoundedArray
from jax_tpu_embedding.spax.primitives.bounded_shape import BoundedShapedArray
from jax_tpu_embedding.spax.primitives.dynamic_slice_csr import dynamic_slice_csr
from jax_tpu_embedding.spax.primitives.dynamic_slice_csr import dynamic_slice_csr_p
from jax_tpu_embedding.spax.primitives.sc_all_to_all import sc_all_to_all
from jax_tpu_embedding.spax.primitives.sc_bincount import sc_bincount
from jax_tpu_embedding.spax.primitives.sc_coo_to_csr import sc_coo_to_csr
from jax_tpu_embedding.spax.primitives.sc_coo_to_csr import sc_coo_to_csr_p
from jax_tpu_embedding.spax.primitives.sc_gather import FILTER_INDEX_FRONTEND_ATTR
from jax_tpu_embedding.spax.primitives.sc_gather import sc_gather
from jax_tpu_embedding.spax.primitives.sc_gather import sc_gather_p
from jax_tpu_embedding.spax.primitives.sc_scatter import sc_scatter
from jax_tpu_embedding.spax.primitives.sc_scatter import sc_scatter_p
from jax_tpu_embedding.spax.primitives.sc_sort_lexicographic import sc_sort_lexicographic
from jax_tpu_embedding.spax.primitives.sc_sort_lexicographic import sc_sort_lexicographic_p
from jax_tpu_embedding.spax.primitives.sc_sparse_gather import PAD_WIDTH as SPARSE_GATHER_PAD_WIDTH
from jax_tpu_embedding.spax.primitives.sc_sparse_gather import sc_sparse_gather
from jax_tpu_embedding.spax.primitives.sc_sparse_gather import sc_sparse_gather_p
from jax_tpu_embedding.spax.primitives.sparse_iota import sparse_iota
from jax_tpu_embedding.spax.primitives.sparse_iota import sparse_iota_p
from jax_tpu_embedding.spax.primitives.sparse_map_row import sparse_map_row
from jax_tpu_embedding.spax.primitives.sparse_map_row import sparse_map_row_p

__all__ = [
    "BoundedArray",
    "BoundedShapedArray",
    "FILTER_INDEX_FRONTEND_ATTR",
    "SPARSE_GATHER_PAD_WIDTH",
    "dynamic_slice_csr",
    "dynamic_slice_csr_p",
    "sc_all_to_all",
    "sc_bincount",
    "sc_coo_to_csr",
    "sc_coo_to_csr_p",
    "sc_gather",
    "sc_gather_p",
    "sc_scatter",
    "sc_scatter_p",
    "sc_sort_lexicographic",
    "sc_sort_lexicographic_p",
    "sc_sparse_gather",
    "sc_sparse_gather_p",
    "sparse_iota",
    "sparse_iota_p",
    "sparse_map_row",
    "sparse_map_row_p",
]
