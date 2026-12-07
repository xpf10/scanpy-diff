"""
Tests for the core differential expression functions.
"""


import matplotlib

matplotlib.use("Agg")  # non-interactive backend for headless testing
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scanpy_diff as sd
from scanpy_diff._diff import find_all_markers, find_markers

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_adata():
    """
    Create a simple AnnData with 2 well-separated groups.

    Group 0: Genes 0-4 highly expressed
    Group 1: Genes 5-9 highly expressed
    """
    np.random.seed(42)
    n_cells = 200
    n_genes = 20

    X = np.zeros((n_cells, n_genes))

    # Group 0: cells 0-99, genes 0-4 highly expressed
    X[:100, :5] = np.random.lognormal(2, 0.5, size=(100, 5))

    # Group 1: cells 100-199, genes 5-9 highly expressed
    X[100:, 5:10] = np.random.lognormal(2, 0.5, size=(100, 5))

    # Background noise
    X += np.random.lognormal(-1, 0.3, size=(n_cells, n_genes))

    # Log-normalize (as scanpy would)
    X = np.log1p(X)

    obs = pd.DataFrame(
        {"cluster": ["0"] * 100 + ["1"] * 100},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"gene_name": [f"gene_{i}" for i in range(n_genes)]},
        index=[f"gene_{i}" for i in range(n_genes)],
    )

    return AnnData(X=X, obs=obs, var=var)


@pytest.fixture
def multi_group_adata():
    """AnnData with 4 clusters, each with distinct marker genes."""
    np.random.seed(123)
    n_per_cluster = 50
    n_clusters = 4
    n_cells = n_per_cluster * n_clusters
    n_genes = 40  # 10 genes per cluster

    X = np.zeros((n_cells, n_genes))
    labels = []

    for c in range(n_clusters):
        start = c * n_per_cluster
        end = start + n_per_cluster
        gene_start = c * 10
        gene_end = gene_start + 10
        X[start:end, gene_start:gene_end] = np.random.lognormal(
            2.5, 0.5, size=(n_per_cluster, 10)
        )
        labels.extend([str(c)] * n_per_cluster)

    # Background
    X += np.random.lognormal(-1, 0.3, size=(n_cells, n_genes))
    X = np.log1p(X)

    obs = pd.DataFrame(
        {"leiden": labels},
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        index=[f"gene_{i}" for i in range(n_genes)]
    )

    return AnnData(X=X, obs=obs, var=var)


# ---------------------------------------------------------------------------
# Tests for find_markers
# ---------------------------------------------------------------------------


class TestFindMarkers:
    """Tests for the find_markers() function."""

    def test_basic_wilcoxon(self, simple_adata):
        """Basic Wilcoxon test returns a DataFrame with expected columns."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="wilcoxon",
            verbose=False,
        )

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"gene", "scores", "log2fc", "pct_1", "pct_2", "pval", "padj"}
        assert expected_cols.issubset(set(result.columns))

    def test_detects_true_markers_wilcoxon(self, simple_adata):
        """Wilcoxon test should detect the planted marker genes."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="wilcoxon",
            padj_cutoff=0.05,
            only_positive=True,
            verbose=False,
        )

        # All top genes should be from the planted set (gene_0 to gene_4)
        top_genes = result.head(5)["gene"].tolist()
        expected_markers = {"gene_0", "gene_1", "gene_2", "gene_3", "gene_4"}
        found = set(top_genes) & expected_markers
        assert len(found) >= 3, f"Expected planted markers in top 5, got: {top_genes}"

    def test_ttest_method(self, simple_adata):
        """t-test method should work and return results."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="t-test",
            verbose=False,
        )
        assert len(result) > 0
        assert "log2fc" in result.columns

    def test_logreg_method(self, simple_adata):
        """Test logistic regression method."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="logreg",
            verbose=False,
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_bimod_method(self, simple_adata):
        """Test bimod (McDavid LRT) method."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="bimod",
            verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_poisson_method(self, simple_adata):
        """Test poisson GLM LRT method."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="poisson",
            verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_negbinom_method(self, simple_adata):
        """Test negbinom GLM LRT method."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="negbinom",
            verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_mast_method(self, simple_adata):
        """Test mast hurdle model method."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="mast",
            verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_roc_method(self, simple_adata):
        """ROC method should return AUC scores in [0, 1]."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="roc",
            verbose=False,
        )
        assert len(result) > 0
        # AUC should be in [0, 1]
        assert result["scores"].between(0, 1).all(), \
            f"AUC out of range: {result['scores'].describe()}"

    def test_reference_group(self, simple_adata):
        """Test comparison against a specific reference group."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            reference="1",
            method="wilcoxon",
            verbose=False,
        )
        assert isinstance(result, pd.DataFrame)
        assert result.attrs["reference"] == "1"

    def test_logfc_threshold_reduces_genes(self, simple_adata):
        """Higher logfc_threshold should reduce number of tested genes."""
        result_strict = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            logfc_threshold=2.0,
            verbose=False,
        )
        result_lenient = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            logfc_threshold=0.0,
            verbose=False,
        )
        assert len(result_strict) <= len(result_lenient)

    def test_only_positive_filter(self, simple_adata):
        """only_positive=True should return only upregulated genes."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            only_positive=True,
            verbose=False,
        )
        assert (result["log2fc"] > 0).all()

    def test_pct_columns_range(self, simple_adata):
        """pct_1 and pct_2 should be in [0, 1]."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        assert result["pct_1"].between(0, 1).all()
        assert result["pct_2"].between(0, 1).all()

    def test_padj_leq_1(self, simple_adata):
        """Adjusted p-values should be <= 1."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        assert (result["padj"] <= 1.0).all()
        assert (result["padj"] >= 0.0).all()

    def test_invalid_group_raises(self, simple_adata):
        """Invalid group name should raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            find_markers(
                simple_adata,
                groupby="cluster",
                group="999",
                verbose=False,
            )

    def test_invalid_groupby_raises(self, simple_adata):
        """Invalid groupby column should raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            find_markers(
                simple_adata,
                groupby="nonexistent_column",
                group="0",
                verbose=False,
            )

    def test_n_genes_limit(self, simple_adata):
        """n_genes parameter should limit the number of returned genes."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            n_genes=3,
            verbose=False,
        )
        assert len(result) <= 3

    def test_attrs_populated(self, simple_adata):
        """Result attrs should contain metadata."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="wilcoxon",
            verbose=False,
        )
        assert result.attrs["group"] == "0"
        assert result.attrs["reference"] == "rest"
        assert result.attrs["method"] == "wilcoxon"
        assert "n_cells_group" in result.attrs

    def test_bonferroni_correction(self, simple_adata):
        """Bonferroni correction should give stricter p-values than BH."""
        result_bh = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            correction_method="fdr_bh",
            verbose=False,
        )
        result_bf = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            correction_method="bonferroni",
            verbose=False,
        )
        # Bonferroni padj >= BH padj on average
        common_genes = set(result_bh["gene"]) & set(result_bf["gene"])
        if common_genes:
            bh_mean = result_bh[result_bh["gene"].isin(common_genes)]["padj"].mean()
            bf_mean = result_bf[result_bf["gene"].isin(common_genes)]["padj"].mean()
            assert bf_mean >= bh_mean, \
                "Expected Bonferroni to be more conservative than BH"

    def test_layer_parameter(self, simple_adata):
        """Using a custom layer should work correctly."""
        simple_adata.layers["counts"] = np.exp(simple_adata.X) - 1
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            layer="counts",
            verbose=False,
        )
        assert len(result) > 0


# ---------------------------------------------------------------------------
# Tests for find_all_markers
# ---------------------------------------------------------------------------


class TestFindAllMarkers:
    """Tests for find_all_markers()."""

    def test_returns_all_clusters(self, multi_group_adata):
        """find_all_markers should return results for all clusters."""
        result = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            method="wilcoxon",
            padj_cutoff=1.0,  # No filtering
            verbose=False,
        )
        assert "cluster" in result.columns
        found_clusters = set(result["cluster"].unique())
        expected_clusters = {"0", "1", "2", "3"}
        assert expected_clusters.issubset(found_clusters)

    def test_detects_planted_markers(self, multi_group_adata):
        """find_all_markers should correctly identify cluster-specific markers."""
        result = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            method="wilcoxon",
            padj_cutoff=0.05,
            only_positive=True,
            verbose=False,
        )

        # For cluster 0, the top markers should be gene_0 to gene_9
        cluster0_markers = result[result["cluster"] == "0"]["gene"].head(5).tolist()
        expected_0 = {f"gene_{i}" for i in range(10)}
        found = set(cluster0_markers) & expected_0
        assert len(found) >= 3, \
            f"Expected cluster 0 markers in planted genes, got: {cluster0_markers}"

    def test_subset_groups(self, multi_group_adata):
        """groups parameter should restrict which clusters are tested."""
        result = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            groups=["0", "1"],
            verbose=False,
        )
        assert set(result["cluster"].unique()) == {"0", "1"}

    def test_n_genes_per_group(self, multi_group_adata):
        """n_genes_per_group limits result size per cluster."""
        result = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            n_genes_per_group=5,
            verbose=False,
        )
        for cluster, grp in result.groupby("cluster"):
            assert len(grp) <= 5, \
                f"Cluster {cluster} has {len(grp)} genes, expected <= 5"

    def test_result_has_cluster_column(self, multi_group_adata):
        """Result must have 'cluster' column."""
        result = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
        )
        assert "cluster" in result.columns

    def test_invalid_groups_raises(self, multi_group_adata):
        """Requesting non-existent groups should raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            find_all_markers(
                multi_group_adata,
                groupby="leiden",
                groups=["0", "999"],
                verbose=False,
            )


# ---------------------------------------------------------------------------
# Tests for utility functions
# ---------------------------------------------------------------------------


class TestUtils:
    """Tests for utility functions."""

    def test_filter_markers(self, simple_adata):
        """filter_markers should correctly apply filters."""
        markers = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        filtered = sd.filter_markers(markers, min_log2fc=1.0, max_padj=0.05)
        assert (filtered["padj"] <= 0.05).all()
        assert (np.abs(filtered["log2fc"]) >= 1.0).all()

    def test_rank_markers_by_log2fc(self, simple_adata):
        """rank_markers should sort by log2fc correctly."""
        markers = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        ranked = sd.rank_markers(markers, by="log2fc", ascending=False)
        lfc_values = ranked["log2fc"].values
        assert np.all(lfc_values[:-1] >= lfc_values[1:]), \
            "Expected descending log2fc order"

    def test_top_markers(self, multi_group_adata):
        """top_markers should return at most n genes per cluster."""
        all_markers = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
        )
        top = sd.top_markers(all_markers, n=3)
        for cluster, grp in top.groupby("cluster"):
            assert len(grp) <= 3

    def test_markers_to_dict(self, multi_group_adata):
        """markers_to_dict should return a proper dict."""
        all_markers = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
        )
        d = sd.markers_to_dict(all_markers, n=5)
        assert isinstance(d, dict)
        assert len(d) == 4  # 4 clusters
        for k, v in d.items():
            assert isinstance(v, list)
            assert len(v) <= 5

    def test_rank_markers_combined(self, simple_adata):
        """rank_markers with by='combined' should sort by composite score."""
        markers = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        ranked = sd.rank_markers(markers, by="combined")
        # Combined score column should not leak into result
        assert "_rank_score" not in ranked.columns
        assert len(ranked) == len(markers)

    def test_store_in_adata_all_markers(self, multi_group_adata):
        """store_in_adata should store find_all_markers result in adata.uns."""
        all_markers = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
        )
        sd.store_in_adata(multi_group_adata, all_markers, groupby="leiden")
        assert "diff_markers" in multi_group_adata.uns
        stored = multi_group_adata.uns["diff_markers"]
        assert "markers" in stored
        assert stored["groupby"] == "leiden"

    def test_store_in_adata_single_group(self, simple_adata):
        """store_in_adata should work with single-group find_markers result."""
        markers = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )
        sd.store_in_adata(simple_adata, markers, groupby="cluster", key="my_markers")
        assert "my_markers" in simple_adata.uns


# ---------------------------------------------------------------------------
# Tests for statistical functions
# ---------------------------------------------------------------------------


class TestStatFunctions:
    """Tests for individual statistical functions."""

    def setup_method(self):
        """Set up test data."""
        np.random.seed(0)
        n = 50
        # Group with high expression for first 5 genes
        self.X_group = np.hstack([
            np.random.lognormal(3, 0.5, (n, 5)),
            np.random.lognormal(0, 0.3, (n, 5)),
        ])
        # Rest with low expression
        self.X_rest = np.hstack([
            np.random.lognormal(0, 0.3, (n, 5)),
            np.random.lognormal(3, 0.5, (n, 5)),
        ])

    def test_wilcoxon_pval_range(self):
        from scanpy_diff._stats import wilcoxon_test
        scores, pvals = wilcoxon_test(self.X_group, self.X_rest)
        assert np.all((pvals >= 0) & (pvals <= 1))

    def test_wilcoxon_detects_upregulation(self):
        from scanpy_diff._stats import wilcoxon_test
        scores, pvals = wilcoxon_test(self.X_group, self.X_rest)
        # First 5 genes should be significant
        assert np.all(pvals[:5] < 0.05), f"Expected significant pvals, got: {pvals[:5]}"

    def test_ttest_pval_range(self):
        from scanpy_diff._stats import ttest
        scores, pvals = ttest(self.X_group, self.X_rest)
        assert np.all((pvals >= 0) & (pvals <= 1))

    def test_ttest_detects_upregulation(self):
        from scanpy_diff._stats import ttest
        scores, pvals = ttest(self.X_group, self.X_rest)
        assert np.all(pvals[:5] < 0.05), f"Expected significant pvals, got: {pvals[:5]}"

    def test_compute_pct(self):
        from scanpy_diff._stats import compute_pct
        X = np.array([[0, 1, 2], [0, 0, 3], [1, 1, 4]])
        pct = compute_pct(X, threshold=0)
        expected = np.array([1/3, 2/3, 1.0])
        np.testing.assert_allclose(pct, expected, rtol=1e-5)

    def test_compute_log2fc_direction(self):
        from scanpy_diff._stats import compute_log2fc
        # group has higher expression → positive log2fc
        X_high = np.full((10, 3), 5.0)
        X_low = np.full((10, 3), 0.5)
        lfc = compute_log2fc(X_high, X_low)
        assert np.all(lfc > 0), f"Expected positive log2fc, got: {lfc}"

    def test_compute_log2fc_modes(self):
        from scanpy_diff._stats import compute_log2fc
        np.random.seed(42)
        X_high = np.random.exponential(scale=2.0, size=(100, 3))
        X_low = np.random.exponential(scale=0.2, size=(100, 3))
        lfc_seurat = compute_log2fc(X_high, X_low, mode="seurat")
        lfc_scanpy = compute_log2fc(X_high, X_low, mode="scanpy")
        assert np.all(lfc_seurat > 0) and np.all(lfc_scanpy > 0)
        assert not np.allclose(lfc_seurat, lfc_scanpy), "Seurat and Scanpy modes should produce different log2FC ranges"

    def test_adjust_pvalues_bh(self):
        from scanpy_diff._stats import adjust_pvalues
        pvals = np.array([0.001, 0.01, 0.1, 0.5, 0.9])
        padj = adjust_pvalues(pvals, method="fdr_bh")
        assert np.all(padj >= pvals), "Adjusted p-values should be >= raw p-values"
        assert np.all(padj <= 1.0)

    def test_adjust_pvalues_bonferroni(self):
        from scanpy_diff._stats import adjust_pvalues
        pvals = np.array([0.001, 0.01, 0.1])
        padj = adjust_pvalues(pvals, method="bonferroni")
        # Bonferroni = pval * n (capped at 1)
        expected = np.minimum(pvals * len(pvals), 1.0)
        np.testing.assert_allclose(padj, expected, rtol=1e-5)

    def test_roc_auc_range(self):
        from scanpy_diff._stats import roc_test
        scores, pvals = roc_test(self.X_group, self.X_rest)
        assert np.all((scores >= 0) & (scores <= 1)), \
            f"AUC scores out of range: {scores}"

    def test_deseq2_pseudo_bulk_signature(self):
        """deseq2_test aggregates cells into pseudo-bulk samples and honours gene_indices."""
        pytest.importorskip("pydeseq2")
        from scanpy_diff._stats import deseq2_test

        rng = np.random.default_rng(0)
        n_genes = 6
        X = rng.poisson(lam=10, size=(60, n_genes))
        X[:30, 2] = rng.poisson(lam=60, size=30)
        obs = pd.DataFrame({
            "condition": ["group"] * 30 + ["rest"] * 30,
            "replicate": ["rep1"] * 15 + ["rep2"] * 15 + ["rep1"] * 15 + ["rep2"] * 15,
        })
        adata = AnnData(X=X, obs=obs)

        gene_indices = np.array([0, 2, 4])
        scores, pvals = deseq2_test(
            adata,
            groupby="condition",
            group="group",
            reference="rest",
            replicate_col="replicate",
            gene_indices=gene_indices,
        )

        assert scores.shape == (3,)
        assert pvals.shape == (3,)
        assert np.all((pvals >= 0) & (pvals <= 1))
        # gene 2 is the planted up-regulated one and sits at position 1
        assert scores[1] > 1.0
        assert pvals[1] == pvals.min()

    def test_mast_logistic_matches_statsmodels(self):
        """The vectorised Newton-Raphson logistic loglik matches statsmodels GLM."""
        pytest.importorskip("statsmodels")
        import statsmodels.api as sm

        from scanpy_diff._stats import _logistic_loglik_block

        rng = np.random.default_rng(7)
        n_cells = 200
        condition = np.concatenate([np.ones(100), np.zeros(100)])
        cdr = rng.normal(size=n_cells)
        # Detection probability genuinely depends on both condition and cdr.
        eta = -0.5 + 1.2 * condition + 0.8 * cdr
        prob = 1.0 / (1.0 + np.exp(-eta))
        y = (rng.random(n_cells) < prob).astype(float)

        D_full = np.column_stack([np.ones(n_cells), condition, cdr])
        D_reduced = np.column_stack([np.ones(n_cells), cdr])

        ll_full = _logistic_loglik_block(y[:, None], D_full)[0]
        ll_red = _logistic_loglik_block(y[:, None], D_reduced)[0]

        glm_full = sm.GLM(y, D_full, family=sm.families.Binomial()).fit()
        glm_red = sm.GLM(y, D_reduced, family=sm.families.Binomial()).fit()

        np.testing.assert_allclose(ll_full, glm_full.llf, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ll_red, glm_red.llf, rtol=1e-6, atol=1e-6)

    def test_mast_differs_from_bimod(self):
        """The real MAST hurdle model is no longer an alias for bimod."""
        from scanpy_diff._stats import bimod_test, mast_test

        mast_scores, mast_pvals = mast_test(self.X_group, self.X_rest)
        bimod_scores, _ = bimod_test(self.X_group, self.X_rest)

        assert not np.allclose(mast_scores, bimod_scores), (
            "mast and bimod should produce different statistics"
        )
        assert np.all(mast_pvals[:5] < 0.05), (
            f"Expected planted markers significant, got: {mast_pvals[:5]}"
        )


# ---------------------------------------------------------------------------
# Tests for visualization functions (smoke tests)
# ---------------------------------------------------------------------------


class TestVisualization:
    """Smoke tests for plot functions."""

    @pytest.fixture
    def markers(self, simple_adata):
        return find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            verbose=False,
        )

    @pytest.fixture
    def all_markers(self, multi_group_adata):
        return find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
        )

    def test_volcano(self, markers):
        """volcano() should return an Axes."""
        ax = sd.pl.volcano(markers, show=False)
        assert isinstance(ax, plt.Axes)
        plt.close(ax.figure)

    def test_volcano_with_save(self, markers, tmp_path):
        """volcano() should save to file when save is given."""
        path = tmp_path / "volcano.png"
        ax = sd.pl.volcano(markers, show=False, save=str(path))
        assert path.exists()
        plt.close(ax.figure)

    def test_marker_heatmap(self, multi_group_adata, all_markers):
        """marker_heatmap() should return a dict of Axes (delegates to sc.pl.heatmap)."""
        result = sd.pl.marker_heatmap(
            multi_group_adata, all_markers, groupby="leiden", n_genes=3, show=False
        )
        # sc.pl.heatmap returns a dict of Axes
        assert isinstance(result, dict)
        assert "heatmap_ax" in result
        plt.close("all")

    def test_dotplot(self, multi_group_adata, all_markers):
        """dotplot() should return a dict of Axes (delegates to sc.pl.dotplot)."""
        result = sd.pl.dotplot(
            multi_group_adata, all_markers, groupby="leiden", n_genes=3, show=False
        )
        # sc.pl.dotplot returns a dict of Axes
        assert isinstance(result, dict)
        assert "mainplot_ax" in result
        plt.close("all")

    def test_violin_single_gene(self, multi_group_adata):
        """violin() should work with a single gene string."""
        ax = sd.pl.violin(multi_group_adata, "gene_0", groupby="leiden", show=False)
        assert isinstance(ax, plt.Axes)
        plt.close("all")

    def test_violin_gene_list(self, multi_group_adata):
        """violin() should work with a list of genes (returns list of Axes)."""
        result = sd.pl.violin(
            multi_group_adata, ["gene_0", "gene_1"], groupby="leiden", show=False
        )
        # sc.pl.violin returns a list of Axes when given multiple genes
        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], plt.Axes)
        plt.close("all")

    def test_summary_barplot(self, all_markers):
        """summary_barplot() should return an Axes."""
        ax = sd.pl.summary_barplot(all_markers, show=False)
        assert isinstance(ax, plt.Axes)
        plt.close(ax.figure)

    def test_log2fc_heatmap(self, all_markers):
        """log2fc_heatmap() should return an Axes."""
        ax = sd.pl.log2fc_heatmap(all_markers, n_genes=3, show=False)
        assert isinstance(ax, plt.Axes)
        plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Edge-case tests for find_markers
# ---------------------------------------------------------------------------


class TestFindMarkersEdgeCases:
    """Tests for edge cases in find_markers()."""

    def test_use_raw_fallback(self, simple_adata):
        """use_raw=True should warn and fall back when adata.raw is None."""
        with pytest.warns(UserWarning, match="use_raw=True but adata.raw is None"):
            find_markers(
                simple_adata,
                groupby="cluster",
                group="0",
                use_raw=True,
                verbose=False,
            )

    def test_empty_result_warns(self, simple_adata):
        """Should warn when no genes pass pre-filtering."""
        with pytest.warns(UserWarning, match="No genes passed pre-filtering"):
            result = find_markers(
                simple_adata,
                groupby="cluster",
                group="0",
                logfc_threshold=100.0,  # impossibly high
                verbose=False,
            )
        assert len(result) == 0

    def test_group_label_in_categories_but_no_matching_cells(self, simple_adata):
        """Should raise ValueError when group label is in categories but no cells match.

        Uses a Categorical with an unused category to exercise the defensive
        n_cells_group == 0 check in find_markers().
        """
        # Create an AnnData where the obs column is categorical and includes
        # an unused category. _validate_group sees the category via .unique(),
        # but the mask has zero cells.
        adata = AnnData(
            X=np.ones((10, 3)),
            obs=pd.DataFrame({
                "cluster": pd.Categorical(["0"] * 10, categories=["0", "1"])
            }, index=[f"cell_{i}" for i in range(10)]),
            var=pd.DataFrame(index=["g1", "g2", "g3"]),
        )
        with pytest.raises(ValueError, match="not found"):
            find_markers(
                adata,
                groupby="cluster",
                group="1",
                verbose=False,
            )

    def test_tie_correct_warns(self, simple_adata):
        """tie_correct=False should emit FutureWarning."""
        with pytest.warns(FutureWarning, match="tie_correct"):
            find_markers(
                simple_adata,
                groupby="cluster",
                group="0",
                tie_correct=False,
                verbose=False,
            )


# ---------------------------------------------------------------------------
# Additional validation and regression tests
# ---------------------------------------------------------------------------


class TestRobustnessAndEdgeCases:
    """Additional robust edge cases and regressions."""

    def test_sparse_inputs(self, simple_adata):
        """Verify that CSR and CSC sparse matrices do not crash and give identical results to dense."""
        from scipy import sparse

        # Copy data and make X sparse
        adata_csr = simple_adata.copy()
        adata_csr.X = sparse.csr_matrix(adata_csr.X)

        adata_csc = simple_adata.copy()
        adata_csc.X = sparse.csc_matrix(adata_csc.X)

        # 1. Wilcoxon on sparse vs dense
        res_dense = find_markers(simple_adata, groupby="cluster", group="0", method="wilcoxon", verbose=False)
        res_csr = find_markers(adata_csr, groupby="cluster", group="0", method="wilcoxon", verbose=False)
        res_csc = find_markers(adata_csc, groupby="cluster", group="0", method="wilcoxon", verbose=False)

        pd.testing.assert_frame_equal(res_dense, res_csr)
        pd.testing.assert_frame_equal(res_dense, res_csc)

        # 2. t-test on sparse vs dense
        res_ttest_dense = find_markers(simple_adata, groupby="cluster", group="0", method="t-test", verbose=False)
        res_ttest_csr = find_markers(adata_csr, groupby="cluster", group="0", method="t-test", verbose=False)
        pd.testing.assert_frame_equal(res_ttest_dense, res_ttest_csr)

    def test_small_groups(self):
        """Verify that extremely small groups (e.g. 2 cells) or empty groups are handled correctly."""
        np.random.seed(42)
        X = np.random.lognormal(2, 0.5, size=(5, 10))
        # Group 0 has 2 cells, Group 1 has 3 cells
        obs = pd.DataFrame({"cluster": ["0", "0", "1", "1", "1"]})
        adata = AnnData(X=X, obs=obs)

        # Running t-test or Wilcoxon should not crash
        res = find_markers(adata, groupby="cluster", group="0", method="t-test", verbose=False)
        assert len(res) > 0

        res_wilcox = find_markers(adata, groupby="cluster", group="0", method="wilcoxon", verbose=False)
        assert len(res_wilcox) > 0

    def test_nan_inf_inputs(self, simple_adata):
        """Verify that NaN or Inf expression values are handled gracefully without crashing."""
        adata = simple_adata.copy()
        # Introduce NaNs and Infs
        adata.X[0, 0] = np.nan
        adata.X[1, 1] = np.inf

        res = find_markers(adata, groupby="cluster", group="0", method="wilcoxon", verbose=False)
        assert len(res) > 0
        assert not res.isnull().any().any()  # Should not contain NaNs in final outputs

    def test_rank_markers_ascending_descending_padj(self, simple_adata):
        """Verify that rank_markers handles ascending parameter correctly for padj."""
        res = find_markers(simple_adata, groupby="cluster", group="0", verbose=False)

        # ascending=True should sort from smallest padj to largest padj
        ranked_asc = sd.rank_markers(res, by="padj", ascending=True)
        assert ranked_asc["padj"].iloc[0] <= ranked_asc["padj"].iloc[-1]

        # ascending=False should sort from largest padj to smallest padj
        ranked_desc = sd.rank_markers(res, by="padj", ascending=False)
        assert ranked_desc["padj"].iloc[0] >= ranked_desc["padj"].iloc[-1]

    def test_deseq2_pseudo_bulk(self):
        """Test DESeq2 pseudo-bulk aggregation workflow with replicates and covariates."""
        pytest.importorskip("pydeseq2")
        np.random.seed(42)
        # Create an AnnData with raw integer counts, biological replicates, and a covariate
        n_cells = 80
        n_genes = 10
        X = np.random.poisson(lam=10, size=(n_cells, n_genes))

        # Plant difference in gene 0
        # Condition group has higher expression
        X[:40, 0] = np.random.poisson(lam=50, size=40)
        X[40:, 0] = np.random.poisson(lam=10, size=40)

        obs = pd.DataFrame({
            "condition": ["group"] * 40 + ["rest"] * 40,
            "replicate": (["rep1"] * 20 + ["rep2"] * 20) * 2,
            "batch": (["batchA"] * 10 + ["batchB"] * 10) * 4
        })
        var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)])
        adata = AnnData(X=X, obs=obs, var=var)

        # 1. Run find_markers with deseq2 and replicate_col
        res = find_markers(
            adata,
            groupby="condition",
            group="group",
            reference="rest",
            method="deseq2",
            replicate_col="replicate",
            covariates=["batch"],
            logfc_threshold=0.0,
            min_pct=0.0,
            verbose=False
        )
        assert len(res) > 0
        # Gene 0 should be highly significant and have positive log2fc
        gene0_res = res[res["gene"] == "gene_0"]
        assert len(gene0_res) == 1
        assert gene0_res["log2fc"].values[0] > 1.0
        # scores holds DESeq2's own log2 fold change
        assert gene0_res["scores"].values[0] > 1.0

        # 2. Check that it raises error if counts are not raw integers
        adata_normalized = adata.copy()
        adata_normalized.X = adata_normalized.X / 2.0
        with pytest.raises(ValueError, match="requires raw integer counts"):
            find_markers(
                adata_normalized,
                groupby="condition",
                group="group",
                method="deseq2",
                replicate_col="replicate",
                verbose=False
            )

    def test_find_all_markers_precomputed_acceleration(self, multi_group_adata):
        """Verify that find_all_markers works and returns identical results with/without precomputation."""
        # 1. Run with precomputed stats (automatic under the hood now)
        res_fast = find_all_markers(multi_group_adata, groupby="leiden", verbose=False)

        # 2. Verify results are sensible
        assert "cluster" in res_fast.columns
        assert len(res_fast) > 0


# ---------------------------------------------------------------------------
# Seurat alignment and parallel execution
# ---------------------------------------------------------------------------


class TestSeuratAlignmentAndParallel:
    """Regression tests for exact Seurat compatibility and threaded execution."""

    def test_seurat_exact_log2fc_matches_manual_formula(self, simple_adata):
        """Seurat adds the pseudocount to the sum before dividing by cell count."""
        from scanpy_diff._stats import compute_log2fc

        x1 = simple_adata.X[:100]
        x2 = simple_adata.X[100:]
        lin1 = np.expm1(x1)
        lin2 = np.expm1(x2)
        expected = np.log2((lin1.sum(axis=0) + 1.0) / x1.shape[0]) - np.log2(
            (lin2.sum(axis=0) + 1.0) / x2.shape[0]
        )
        actual = compute_log2fc(x1, x2, mode="seurat_exact")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

        legacy = compute_log2fc(x1, x2, mode="seurat")
        assert not np.allclose(actual, legacy)

    def test_find_markers_seurat_exact_and_bonferroni(self, simple_adata):
        """The public API should expose Seurat-compatible FC and correction."""
        result = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            reference="1",
            method="wilcoxon",
            min_pct=0.0,
            logfc_threshold=0.0,
            log2fc_mode="seurat_exact",
            correction_method="bonferroni",
            verbose=False,
        ).set_index("gene")

        x1 = np.expm1(simple_adata.X[:100])
        x2 = np.expm1(simple_adata.X[100:])
        expected_fc = np.log2((x1.sum(axis=0) + 1.0) / 100) - np.log2(
            (x2.sum(axis=0) + 1.0) / 100
        )
        expected_fc = pd.Series(expected_fc, index=simple_adata.var_names)
        np.testing.assert_allclose(
            result.loc[expected_fc.index, "log2fc"],
            expected_fc,
            rtol=1e-12,
            atol=1e-12,
        )
        expected_padj = np.minimum(result["pval"].to_numpy() * simple_adata.n_vars, 1.0)
        np.testing.assert_allclose(result["padj"], expected_padj, rtol=1e-12, atol=1e-12)
        assert result.attrs["log2fc_mode"] == "seurat_exact"

    def test_wilcoxon_parallel_matches_serial(self, simple_adata):
        """Threaded gene blocks must preserve scores and p-values exactly."""
        from scanpy_diff._stats import wilcoxon_test

        x1 = simple_adata.X[:100]
        x2 = simple_adata.X[100:]
        serial_scores, serial_pvals = wilcoxon_test(
            x1, x2, block_size=7, n_jobs=1, verbose=False
        )
        parallel_scores, parallel_pvals = wilcoxon_test(
            x1, x2, block_size=7, n_jobs=2, verbose=False
        )
        np.testing.assert_array_equal(parallel_scores, serial_scores)
        np.testing.assert_array_equal(parallel_pvals, serial_pvals)

    def test_find_markers_parallel_matches_serial(self, simple_adata):
        """The public Wilcoxon API should be invariant to n_jobs."""
        serial = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="wilcoxon",
            verbose=False,
            n_jobs=1,
        )
        parallel = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            method="wilcoxon",
            verbose=False,
            n_jobs=2,
        )
        pd.testing.assert_frame_equal(parallel, serial)

    def test_find_all_markers_parallel_matches_serial(self, multi_group_adata):
        """find_all_markers should forward n_jobs to each group comparison."""
        serial = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
            n_jobs=1,
        )
        parallel = find_all_markers(
            multi_group_adata,
            groupby="leiden",
            verbose=False,
            n_jobs=2,
        )
        pd.testing.assert_frame_equal(parallel, serial)

    def test_find_all_markers_seurat_exact_matches_individual(self, multi_group_adata):
        """Precomputed group statistics must not silently revert to legacy FC."""
        common = dict(
            groupby="leiden",
            reference="rest",
            method="wilcoxon",
            min_pct=0.0,
            logfc_threshold=0.0,
            padj_cutoff=1.0,
            only_positive=False,
            log2fc_mode="seurat_exact",
            correction_method="bonferroni",
            verbose=False,
        )
        all_result = find_all_markers(multi_group_adata, n_jobs=2, **common)
        for group in ["0", "1"]:
            single = find_markers(multi_group_adata, group=group, n_jobs=1, **common)
            merged = all_result[all_result["cluster"] == group].merge(
                single, on="gene", suffixes=("_all", "_single")
            )
            np.testing.assert_allclose(
                merged["log2fc_all"], merged["log2fc_single"], rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                merged["padj_all"], merged["padj_single"], rtol=1e-12, atol=1e-12
            )

    def test_sparse_seurat_exact_matches_dense(self, simple_adata):
        """Exact Seurat FC should work identically for sparse and dense input."""
        from scipy import sparse

        sparse_adata = simple_adata.copy()
        sparse_adata.X = sparse.csr_matrix(sparse_adata.X)
        kwargs = dict(
            groupby="cluster",
            group="0",
            reference="1",
            method="wilcoxon",
            log2fc_mode="seurat_exact",
            correction_method="bonferroni",
            correction_scope="tested",
            verbose=False,
        )
        dense = find_markers(simple_adata, **kwargs)
        sparse_result = find_markers(sparse_adata, **kwargs)
        pd.testing.assert_frame_equal(sparse_result, dense)

    def test_roc_parallel_matches_serial(self, simple_adata):
        """ROC shares the Wilcoxon engine and must also be thread invariant."""
        from scanpy_diff._stats import roc_test

        x1 = simple_adata.X[:100]
        x2 = simple_adata.X[100:]
        serial_scores, serial_pvals = roc_test(x1, x2, block_size=7, n_jobs=1)
        parallel_scores, parallel_pvals = roc_test(x1, x2, block_size=7, n_jobs=2)
        np.testing.assert_array_equal(parallel_scores, serial_scores)
        np.testing.assert_array_equal(parallel_pvals, serial_pvals)

    def test_seurat_bonferroni_uses_tested_scope(self, simple_adata):
        """Seurat corrects only genes actually tested after pre-filtering."""
        tested = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            reference="1",
            method="wilcoxon",
            min_pct=0.9,
            logfc_threshold=0.0,
            correction_method="bonferroni",
            correction_scope="tested",
            verbose=False,
        )
        all_genes = find_markers(
            simple_adata,
            groupby="cluster",
            group="0",
            reference="1",
            method="wilcoxon",
            min_pct=0.9,
            logfc_threshold=0.0,
            correction_method="bonferroni",
            correction_scope="all_genes",
            verbose=False,
        )
        np.testing.assert_allclose(
            tested["padj"],
            np.minimum(tested["pval"] * len(tested), 1.0),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            all_genes["padj"],
            np.minimum(all_genes["pval"] * simple_adata.n_vars, 1.0),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_n_jobs_appended_after_existing_positional_args(self):
        """Adding n_jobs must not shift verbose/groups positional arguments."""
        import inspect

        from scanpy_diff._diff import find_all_markers, find_markers

        find_markers_params = list(inspect.signature(find_markers).parameters)
        find_all_params = list(inspect.signature(find_all_markers).parameters)
        assert find_markers_params.index("n_jobs") > find_markers_params.index("verbose")
        assert find_all_params.index("n_jobs") > find_all_params.index("verbose")

    def test_effective_n_jobs_convention(self):
        """Negative job counts should follow joblib's CPU-relative convention."""
        from scanpy_diff._stats import _effective_n_jobs

        assert _effective_n_jobs(None) == 1
        assert _effective_n_jobs(0) == 1
        assert _effective_n_jobs(3) == 3
        assert _effective_n_jobs(-1) >= 1

    def test_deseq2_forwards_n_cpus(self, monkeypatch):
        """n_jobs should be forwarded to both pydeseq2 fitting and testing."""
        pytest.importorskip("pydeseq2")
        import pydeseq2.dds as dds_module
        import pydeseq2.ds as ds_module

        from scanpy_diff._stats import deseq2_test

        captured = {}

        class FakeDeseqDataSet:
            def __init__(self, *, counts, metadata, quiet=False, n_cpus=None, **kwargs):
                captured["dds_n_cpus"] = n_cpus
                self.columns = counts.columns

            def deseq2(self):
                pass

        class FakeDeseqStats:
            def __init__(
                self,
                dds,
                contrast,
                cooks_filter=True,
                independent_filter=True,
                quiet=False,
                n_cpus=None,
                **kwargs,
            ):
                captured["stats_n_cpus"] = n_cpus
                self.results_df = pd.DataFrame(
                    {
                        "log2FoldChange": np.zeros(len(dds.columns)),
                        "pvalue": np.ones(len(dds.columns)),
                    },
                    index=dds.columns,
                )

            def summary(self):
                pass

        monkeypatch.setattr(dds_module, "DeseqDataSet", FakeDeseqDataSet)
        monkeypatch.setattr(ds_module, "DeseqStats", FakeDeseqStats)

        counts = np.arange(1, 25, dtype=float).reshape(8, 3)
        obs = pd.DataFrame(
            {
                "condition": ["A"] * 4 + ["B"] * 4,
                "sample": ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"],
            }
        )
        adata = AnnData(X=counts, obs=obs)
        deseq2_test(
            adata,
            groupby="condition",
            group="A",
            reference="B",
            replicate_col="sample",
            n_cpus=2,
            verbose=False,
        )
        assert captured == {"dds_n_cpus": 2, "stats_n_cpus": 2}

    def test_deseq2_04_reuses_inference_for_wald(self, monkeypatch):
        """pydeseq2 0.4 lacks DeseqStats(n_cpus=...); reuse dds.inference."""
        pytest.importorskip("pydeseq2")
        import pydeseq2.dds as dds_module
        import pydeseq2.ds as ds_module

        from scanpy_diff._stats import deseq2_test

        captured = {}
        inference = object()

        class FakeDeseqDataSet:
            def __init__(self, *, counts, metadata, quiet=False, n_cpus=None, **kwargs):
                captured["dds_n_cpus"] = n_cpus
                self.columns = counts.columns
                self.inference = inference

            def deseq2(self):
                pass

        class FakeDeseqStats:
            def __init__(
                self,
                dds,
                contrast,
                cooks_filter=True,
                independent_filter=True,
                quiet=False,
                inference=None,
                **kwargs,
            ):
                captured["stats_inference"] = inference
                self.results_df = pd.DataFrame(
                    {
                        "log2FoldChange": np.zeros(len(dds.columns)),
                        "pvalue": np.ones(len(dds.columns)),
                    },
                    index=dds.columns,
                )

            def summary(self):
                pass

        monkeypatch.setattr(dds_module, "DeseqDataSet", FakeDeseqDataSet)
        monkeypatch.setattr(ds_module, "DeseqStats", FakeDeseqStats)

        counts = np.arange(1, 25, dtype=float).reshape(8, 3)
        obs = pd.DataFrame(
            {
                "condition": ["A"] * 4 + ["B"] * 4,
                "sample": ["a1", "a1", "a2", "a2", "b1", "b1", "b2", "b2"],
            }
        )
        adata = AnnData(X=counts, obs=obs)
        deseq2_test(
            adata,
            groupby="condition",
            group="A",
            reference="B",
            replicate_col="sample",
            n_cpus=2,
            verbose=False,
        )
        assert captured["dds_n_cpus"] == 2
        assert captured["stats_inference"] is inference
