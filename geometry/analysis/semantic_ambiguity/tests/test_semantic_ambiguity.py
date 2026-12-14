from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.semantic_ambiguity.actual_performance import (
    aggregate_actual_item_performance,
    analyse_actual_geometry_performance,
    discover_performance_files,
    extract_actual_thinkahead_decisions,
    filter_actual_performance_conditions,
)
from analysis.semantic_ambiguity.datasets import (
    _split_reasoning,
    balance_contexts,
    build_prompt_contexts,
    extract_counterfactual_reasoning_contexts,
    extract_generic_contexts,
    load_label_sets,
)
from analysis.semantic_ambiguity.make_place_maps import relabel_map
from analysis.semantic_ambiguity.multiple_hypotheses import analyse_multiple_hypotheses
from analysis.semantic_ambiguity.confirmatory_task_spread import (
    deterministic_condition_split,
    fit_confirmatory_glmms,
    heldout_validation,
    prepare_confirmatory_frames,
)
from analysis.semantic_ambiguity.metrics import (
    annotate_number_subtypes,
    annotate_semantic_subtypes,
    analyse_shift_spread_performance,
    domain_contrast,
    evaluate_cross_domain_set_transfer,
    evaluate_item_level_transfer,
    evaluate_number_subtypes,
    evaluate_semantic_subtypes,
    evaluate_set_classification,
    factor_variance,
    infer_number_subtype,
    infer_semantic_subtype,
    matched_relabelling_analysis,
    run_ambiguity_analysis,
)
from analysis.semantic_ambiguity.run import _restrict_contrast_to_common_items
from experiment.utils.parsing import parse_label_path


class SemanticAmbiguityTests(unittest.TestCase):
    def test_label_sets_cover_requested_categories(self):
        labels = load_label_sets()
        self.assertEqual(
            set(labels),
            {"people", "places", "numbers", "colors", "months", "objects"},
        )
        self.assertEqual(len(labels["months"]), 12)
        self.assertTrue(all(len(labels[name]) == 51 for name in labels if name != "months"))

    def test_list_prefix_removed(self):
        self.assertEqual(
            _split_reasoning("1. Move to node 3.\n2. Then visit node 4."),
            ["Move to node 3.", "Then visit node 4."],
        )

    def test_prompt_context_is_exact_style_and_matched(self):
        data = {
            "start": 0,
            "nodes": [
                {"ID": 0, "X": 0, "Y": 0, "reward": 0},
                {"ID": 1, "X": 0, "Y": 1, "reward": 1},
            ],
            "links": [{"SOURCE": 0, "TARGET": 1}],
        }
        labels = {"people": ["Alice", "Bob"], "places": ["Rome", "Paris"], "numbers": ["0", "1"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "original_naming"
            root.mkdir()
            (root / "trial.json").write_text(json.dumps(data), encoding="utf-8")
            frame = build_prompt_contexts(root.parent, labels, formats=("adjacency",))
        self.assertIn("G describes a graph among nodes Alice, Bob.", set(frame["sentence"]))
        self.assertEqual(frame["set"].nunique(), 3)
        self.assertTrue(frame["masked_all"].str.contains("\\[NODE\\]").all())

    def test_relabel_and_parse(self):
        data = {
            "start": 0,
            "nodes": [{"ID": 0}, {"ID": 1}],
            "links": [{"SOURCE": 0, "TARGET": 1}],
            "optimal_path": [0, 1],
            "optimal_node_mapping": {"0": 0, "1": 1},
        }
        mapped = relabel_map(data, ["Rome", "Paris"])
        self.assertEqual(mapped["start"], "Rome")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mapping.json"
            path.write_text(json.dumps({"Rome": 0, "Paris": 1}), encoding="utf-8")
            self.assertEqual(parse_label_path("[Rome, Paris]", str(path)), [0, 1])

    def test_counterfactual_reasoning_reuses_saved_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            maps = root / "maps"
            results = root / "results" / "model" / "PredictStrategy" / "names_naming" / "order" / "ids" / "1"
            (maps / "names_naming").mkdir(parents=True)
            results.mkdir(parents=True)
            map_data = {
                "start": "Alice",
                "nodes": [{"ID": "Alice"}, {"ID": "Bob"}, {"ID": "Carol"}],
                "links": [{"SOURCE": "Alice", "TARGET": "Bob"}],
            }
            (maps / "names_naming" / "trial.json").write_text(
                json.dumps(map_data), encoding="utf-8"
            )
            pd.DataFrame(
                [{"trialID": "trial", "reasoning": "Move from Alice to Bob."}]
            ).to_csv(results / "results.csv", index=False)
            labels = {
                "people": ["Alice", "Bob", "Carol"],
                "places": ["Rome", "Paris", "Lima"],
                "numbers": ["0", "1", "2"],
                "colors": ["red", "blue", "green"],
                "months": ["January", "February"],
                "objects": ["chair", "table", "spoon"],
            }
            frame = extract_counterfactual_reasoning_contexts(
                results_root=root / "results",
                maps_root=maps,
                label_sets=labels,
                base_sets=("people",),
                mode="focal-only",
                common_items_only=True,
            )
        self.assertEqual(set(frame["set"]), set(labels))
        january = frame[(frame["set"] == "months") & (frame["item"] == "January")].iloc[0]
        self.assertIn("January", january["sentence"])
        self.assertIn("[OTHER_NODE]", january["sentence"])
        self.assertIn("[TARGET]", january["masked_target"])
        self.assertTrue(frame["context_id"].nunique() == 1)

    def test_counterfactual_numeric_neighbours_are_masked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            maps = root / "maps"
            results = root / "results" / "model" / "PredictStrategy" / "original_naming" / "order" / "ids" / "1"
            (maps / "original_naming").mkdir(parents=True)
            results.mkdir(parents=True)
            map_data = {
                "start": 0,
                "nodes": [{"ID": 0}, {"ID": 1}, {"ID": 2}],
                "links": [{"SOURCE": 0, "TARGET": 1}, {"SOURCE": 1, "TARGET": 2}],
            }
            (maps / "original_naming" / "trial.json").write_text(
                json.dumps(map_data), encoding="utf-8"
            )
            pd.DataFrame(
                [{"trialID": "trial", "reasoning": "From node 0, go to 1 or 2 next."}]
            ).to_csv(results / "results.csv", index=False)
            labels = {
                "people": ["Alice", "Bob", "Carol"],
                "colors": ["red", "blue", "green"],
                "months": ["January", "February", "March"],
            }
            frame = extract_counterfactual_reasoning_contexts(
                results_root=root / "results",
                maps_root=maps,
                label_sets=labels,
                base_sets=("numbers",),
                numeric_policy="strict",
                mode="focal-only",
                common_items_only=True,
                min_context_tokens=5,
                reasoning_style="prose",
                candidate_cap_per_base_item=10,
            )
        color_rows = frame[frame["set"] == "colors"]
        self.assertFalse(color_rows["sentence"].str.contains(r"\b(?:0|1|2)\b", regex=True).any())
        self.assertTrue(color_rows["sentence"].str.contains("[OTHER_NODE]", regex=False).any())

    def test_metrics_reduce_duplicate_clusters(self):
        frame = pd.DataFrame({
            "set": ["people"] * 4 + ["places"] * 4 + ["numbers"] * 4,
            "item": ["a"] * 2 + ["b"] * 2 + ["c"] * 2 + ["d"] * 2 + ["1"] * 2 + ["2"] * 2,
            "canonical_item": [0, 0, 1, 1] * 3,
            "match_id": [f"m{i//3}" for i in range(12)],
            "trial_id": [f"t{i//6}" for i in range(12)],
        })
        embeddings = np.vstack([np.eye(3)[i % 3] for i in range(12)])
        item, summary, clusters = run_ambiguity_analysis(frame, embeddings, n_clusters=10)
        self.assertEqual(len(summary), 3)
        self.assertLessEqual(item["effective_cluster_count"].max(), 3)
        self.assertEqual(len(clusters), len(frame))


    def test_generic_corpus_missing_path_is_explicit(self):
        with self.assertRaises(FileNotFoundError):
            extract_generic_contexts(
                "/definitely/missing/bbc-text.csv",
                {"people": ["Alice"]},
                text_column="text",
            )

    def test_factor_variance_accepts_nullable_mixed_source_columns(self):
        frame = pd.DataFrame({
            "set": ["people", "people", "numbers", "numbers"],
            "domain": ["experiment", "generic", "experiment", "generic"],
            "observed_surface": [True, None, False, None],
            "base_set": ["people", None, "numbers", None],
        })
        embeddings = np.eye(4)
        result = factor_variance(frame, embeddings)
        self.assertIn("observed_surface", set(result["factor"]))
        self.assertIn("base_set", set(result["factor"]))

    def test_contrast_restricts_to_items_with_minimum_in_both_domains(self):
        frame = pd.DataFrame({
            "set": ["people"] * 7,
            "item": ["Alice", "Alice", "Alice", "Alice", "Bob", "Bob", "Bob"],
            "domain": [
                "counterfactual_experiment", "counterfactual_experiment",
                "generic", "generic",
                "counterfactual_experiment", "counterfactual_experiment", "generic",
            ],
            "sentence": [f"sentence {index}" for index in range(7)],
        })
        restricted, coverage = _restrict_contrast_to_common_items(
            frame, {"counterfactual_experiment"}, minimum_contexts=2
        )
        self.assertEqual(set(restricted["item"]), {"Alice"})
        self.assertEqual(int(coverage.iloc[0]["common_items"]), 1)

    def test_matched_distances(self):
        frame = pd.DataFrame({
            "set": ["people", "places", "numbers"],
            "item": ["Alice", "Rome", "0"],
            "match_id": ["same"] * 3,
        })
        embeddings = np.eye(3)
        detail, summary = matched_relabelling_analysis(frame, embeddings)
        self.assertEqual(len(detail), 3)
        self.assertEqual(len(summary), 3)

    def test_cross_domain_transfer_reports_per_set_recall(self):
        rows = []
        vectors = []
        bases = {
            "people": np.array([1.0, 0.0, 0.0]),
            "places": np.array([0.0, 1.0, 0.0]),
            "numbers": np.array([0.0, 0.0, 1.0]),
        }
        for domain_shift, domain in ((0.0, "generic"), (0.02, "counterfactual_experiment")):
            for set_name, base in bases.items():
                for item_index in range(4):
                    for context_index in range(3):
                        rows.append({
                            "domain": domain,
                            "set": set_name,
                            "item": f"{set_name}-{item_index}",
                            "canonical_item": item_index,
                        })
                        vector = base.copy()
                        vector[(item_index + context_index) % 3] += domain_shift
                        vectors.append(vector)
        frame = pd.DataFrame(rows)
        overall, per_set, confusion = evaluate_cross_domain_set_transfer(
            frame,
            np.vstack(vectors),
            experiment_domain="counterfactual_experiment",
            generic_domain="generic",
            n_splits=2,
        )
        same = overall[(overall["direction"] == "generic_to_experiment") & (overall["protocol"] == "same_items")]
        self.assertGreater(float(same.iloc[0]["balanced_accuracy"]), 0.9)
        self.assertEqual(set(per_set["set"]), set(bases))
        self.assertFalse(confusion.empty)

    def test_number_subtype_rules_and_classifier(self):
        self.assertEqual(infer_number_subtype("Shares rose by 7 percent.", "7")[0], "percentage_rate")
        self.assertEqual(infer_number_subtype("The match ended 7-2.", "7")[0], "score_result")
        self.assertEqual(infer_number_subtype("The meeting is on 7 May.", "7")[0], "date_time")

        rows = []
        vectors = []
        examples = [
            ("percentage_rate", "Shares rose by {n} percent.", np.array([1.0, 0.0, 0.0])),
            ("score_result", "The match ended {n}-2.", np.array([0.0, 1.0, 0.0])),
            ("date_time", "The meeting is on {n} May.", np.array([0.0, 0.0, 1.0])),
        ]
        for subtype, template, base in examples:
            for number in range(1, 5):
                for repeat in range(3):
                    rows.append({
                        "domain": "generic",
                        "set": "numbers",
                        "item": str(number),
                        "canonical_item": number,
                        "context_id": f"{subtype}-{number}-{repeat}",
                        "sentence": template.format(n=number),
                    })
                    vectors.append(base + repeat * 0.001)
        frame = pd.DataFrame(rows)
        annotations = annotate_number_subtypes(frame)
        self.assertEqual(set(annotations["number_subtype"]), {"percentage_rate", "score_result", "date_time"})
        summary, classification, per_class = evaluate_number_subtypes(
            annotations, np.vstack(vectors), n_splits=2, min_class_contexts=4
        )
        self.assertEqual(len(summary), 3)
        mean = classification[classification["fold"] == "mean"]
        self.assertGreater(float(mean["balanced_accuracy"].max()), 0.9)
        self.assertFalse(per_class.empty)

    def test_item_level_shift_spread_performance(self):
        rows = []
        vectors = []
        class_names = ["people", "places", "numbers"]
        bases = {
            "people": np.array([1.0, 0.0, 0.0]),
            "places": np.array([0.0, 1.0, 0.0]),
            "numbers": np.array([0.0, 0.0, 1.0]),
        }
        for set_index, set_name in enumerate(class_names):
            base = bases[set_name]
            next_base = bases[class_names[(set_index + 1) % len(class_names)]]
            for item_index in range(8):
                item = f"{set_name}-{item_index}"
                alpha = 0.03 + 0.10 * item_index
                for context_index in range(5):
                    generic = base.copy()
                    generic[(set_index + context_index + 1) % 3] += 0.01 * (context_index + 1)
                    rows.append({
                        "domain": "generic",
                        "set": set_name,
                        "item": item,
                        "canonical_item": item_index,
                    })
                    vectors.append(generic)
                    task = (1.0 - alpha) * base + alpha * next_base
                    task[(set_index + context_index + 2) % 3] += 0.005 * (context_index + 1)
                    rows.append({
                        "domain": "counterfactual_experiment",
                        "set": set_name,
                        "item": item,
                        "canonical_item": item_index,
                    })
                    vectors.append(task)
        frame = pd.DataFrame(rows)
        embeddings = np.vstack(vectors)
        contrast_detail, _ = domain_contrast(
            frame,
            embeddings,
            experiment_domain="counterfactual_experiment",
            generic_domain="generic",
            permutations=10,
        )
        item_detail = evaluate_item_level_transfer(
            frame,
            embeddings,
            contrast_detail=contrast_detail,
            experiment_domain="counterfactual_experiment",
            generic_domain="generic",
            n_splits=4,
        )
        self.assertEqual(len(item_detail), 24)
        self.assertTrue({"item_recall", "mean_true_class_probability", "relative_shift"}.issubset(item_detail.columns))
        coefficients, models, correlations, summary = analyse_shift_spread_performance(
            item_detail,
            fixed_effect_columns=("set",),
            permutations=20,
        )
        self.assertFalse(coefficients.empty)
        self.assertFalse(models.empty)
        self.assertFalse(correlations.empty)
        self.assertEqual(set(summary["set"]), set(class_names))
        shift_term = coefficients[
            coefficients["outcome"].eq("mean_true_class_probability")
            & coefficients["model"].eq("shift_only_pooled")
            & coefficients["term"].eq("z_shift")
        ]
        self.assertLess(float(shift_term.iloc[0]["coefficient"]), 0.0)

    def test_generalised_subtype_rules_and_classifier(self):
        cases = [
            ("people", "David said the proposal would continue.", "David", "quoted_speaker"),
            ("places", "London announced new restrictions.", "London", "government_metonymy"),
            ("colors", "The company remained in the red.", "red", "financial_idiom"),
            ("objects", "The chair of the committee spoke.", "chair", "institutional_role"),
            ("objects", "She travelled by bicycle.", "bicycle", "transport"),
            ("months", "The meeting is on 7 May.", "May", "exact_calendar_date"),
        ]
        for semantic_set, sentence, item, expected in cases:
            self.assertEqual(infer_semantic_subtype(semantic_set, sentence, item)[0], expected)

        rows = []
        vectors = []
        templates = {
            "people": [
                ("quoted_speaker", "{item} said the plan would continue.", np.array([1.0, 0.0, 0.0, 0.0])),
                ("possessive_reference", "{item}'s proposal was accepted.", np.array([0.0, 1.0, 0.0, 0.0])),
            ],
            "places": [
                ("government_metonymy", "{item} announced new restrictions.", np.array([0.0, 0.0, 1.0, 0.0])),
                ("origin_destination", "Flights travelled to {item}.", np.array([0.0, 0.0, 0.0, 1.0])),
            ],
        }
        items = {"people": ["David", "Michael", "Henry"], "places": ["London", "Paris", "Berlin"]}
        for semantic_set, subtype_templates in templates.items():
            for subtype, template, base in subtype_templates:
                for item in items[semantic_set]:
                    for repeat in range(3):
                        rows.append({
                            "domain": "generic",
                            "set": semantic_set,
                            "item": item,
                            "canonical_item": item,
                            "context_id": f"{semantic_set}-{subtype}-{item}-{repeat}",
                            "sentence": template.format(item=item),
                        })
                        vectors.append(base + repeat * 0.001)
        frame = pd.DataFrame(rows)
        annotations = annotate_semantic_subtypes(frame, ["people", "places"])
        self.assertEqual(set(annotations["semantic_set"]), {"people", "places"})
        summary, classification, per_class = evaluate_semantic_subtypes(
            annotations, np.vstack(vectors), n_splits=2, min_class_contexts=4
        )
        self.assertEqual(set(summary["semantic_set"]), {"people", "places"})
        mean = classification[classification["fold"] == "mean"]
        self.assertGreater(float(mean["balanced_accuracy"].min()), 0.9)
        self.assertFalse(per_class.empty)


    def test_actual_performance_condition_filter_requires_shared_exact_conditions(self):
        frame = pd.DataFrame([
            {
                "set": semantic_set,
                "item": f"{semantic_set}-{index}",
                "model": model,
                "strategy": strategy,
                "graph_description_order": order,
                "output_format": "ids",
                "task_desc_id": "0",
                "performance_condition": f"{model}|{strategy}|{order}|ids|0",
                "n_decisions": 10,
            }
            for semantic_set, model, strategy, order, index in (
                ("people", "gpt-4.1", "CoTStrategy", "sorted", 0),
                ("numbers", "gpt-4.1", "CoTStrategy", "sorted", 1),
                ("numbers", "gpt-4.1", "CoTStrategy", "random", 2),
                ("people", "gpt-4o", "CoTStrategy", "sorted", 3),
                ("numbers", "gpt-4o", "CoTStrategy", "sorted", 4),
            )
        ])
        matched, coverage = filter_actual_performance_conditions(
            frame,
            models="gpt-4.1",
            strategies="CoTStrategy",
            require_shared_conditions=True,
            shared_sets="people,numbers",
        )
        self.assertEqual(matched["performance_condition"].nunique(), 1)
        self.assertEqual(set(matched["set"]), {"people", "numbers"})
        self.assertEqual(set(matched["graph_description_order"]), {"sorted"})
        self.assertFalse(coverage.empty)


    def test_actual_performance_filters_random_numbering_and_matches_grid_depth(self):
        rows = [
            {
                "set": semantic_set,
                "item": item,
                "model": "gpt-4.1",
                "strategy": "CoTStrategy",
                "graph_naming": naming,
                "graph_description_order": "sorted",
                "output_format": "ids",
                "task_desc_id": "0",
                "performance_condition": "gpt-4.1|CoTStrategy|sorted|ids|0",
                "grid_size": grid,
                "depth_id": depth,
                "n_decisions": 10,
            }
            for semantic_set, item, naming, grid, depth in (
                ("people", "Alice", "names_naming", "X5Y5", 1),
                ("numbers", "7", "random_naming", "X5Y5", 1),
                ("numbers", "8", "original_naming", "X5Y5", 1),
                ("people", "Bob", "names_naming", "X6Y6", 2),
                ("numbers", "9", "random_naming", "X6Y6", 3),
            )
        ]
        matched, coverage = filter_actual_performance_conditions(
            pd.DataFrame(rows),
            models="gpt-4.1",
            strategies="CoTStrategy",
            graph_namings="names_naming,random_naming",
            require_shared_conditions=True,
            shared_sets="people,numbers",
            match_grid_depth=True,
        )
        self.assertEqual(set(matched["graph_naming"]), {"names_naming", "random_naming"})
        self.assertEqual(set(matched["grid_size"]), {"X5Y5"})
        self.assertEqual(set(pd.to_numeric(matched["depth_id"])), {1})
        self.assertEqual(matched["analysis_condition"].nunique(), 1)
        self.assertEqual(set(matched["set"]), {"people", "numbers"})
        self.assertFalse(coverage.empty)

    def test_actual_geometry_regression_uses_behavioural_accuracy(self):
        rows = []
        for item_index in range(12):
            shift = 0.10 + 0.05 * item_index
            spread = 0.50 + 0.01 * (item_index % 3)
            for condition in ("prompt0", "prompt1"):
                rows.append({
                    "set": "people",
                    "item": f"name-{item_index}",
                    "item_key": f"people::name-{item_index}",
                    "performance_condition": condition,
                    "n_decisions": 20,
                    "n_trials": 20,
                    "planning_decision_accuracy": 0.95 - 0.9 * shift + (0.02 if condition == "prompt1" else 0.0),
                    "mean_reward_fraction": 0.90 - 0.7 * shift,
                    "task_success_rate": 0.85 - 0.6 * shift,
                    "solvability_preservation_rate": 0.95 - 0.9 * shift,
                    "centroid_shift_cosine_distance": shift,
                    "generic_spread": spread,
                    "experiment_spread": 0.2,
                    "relative_shift": shift / spread,
                    "cosine_energy_distance": shift + 0.1,
                    "cross_domain_knn_mixing": 0.4 - 0.2 * shift,
                })
        coefficients, models, correlations, summary = analyse_actual_geometry_performance(
            pd.DataFrame(rows), permutations=20
        )
        term = coefficients[
            coefficients["outcome"].eq("planning_decision_accuracy")
            & coefficients["model"].eq("shift_only_controls")
            & coefficients["term"].eq("z_shift")
        ]
        self.assertLess(float(term.iloc[0]["coefficient"]), 0.0)
        self.assertFalse(models.empty)
        self.assertFalse(correlations.empty)
        self.assertEqual(int(summary.iloc[0]["n_items"]), 12)

    def test_actual_thinkahead_performance_uses_saved_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_dir = (
                root / "results" / "model" / "PredictStrategy" / "names_naming"
                / "sorted_nodes_sorted_edges" / "ids" / "0"
            )
            result_dir.mkdir(parents=True)
            raw_result = result_dir / "results.csv"
            pd.DataFrame([{"trialID": "trial", "path": "[Alice, Bob]"}]).to_csv(
                raw_result, index=False
            )
            analysis = pd.DataFrame([
                {
                    "TrialID": "trial",
                    "original_path": "[0, 1, 2]",
                    "valid_path_segment": "[0, 1, 2]",
                    "path_until_mistake": "[]",
                    "percentage_total_rewards_collected_in_valid_segment": 100.0,
                    "task_completed_successfully": True,
                    "label": "success",
                    "error_details": "{'type': 'no_error'}",
                },
                {
                    "TrialID": "trial",
                    "original_path": "[0, 2]",
                    "valid_path_segment": "[0, 2]",
                    "path_until_mistake": "[0]",
                    "percentage_total_rewards_collected_in_valid_segment": 0.0,
                    "task_completed_successfully": False,
                    "label": "mistake-error",
                    "error_details": "{'type': 'no_error'}",
                },
                {
                    "TrialID": "trial",
                    "original_path": "[0]",
                    "valid_path_segment": "[0]",
                    "path_until_mistake": "[0]",
                    "percentage_total_rewards_collected_in_valid_segment": 0.0,
                    "task_completed_successfully": False,
                    "label": "error",
                    "error_details": "{'type': 'no_error'}",
                },
            ])
            analysis.to_csv(result_dir / "path_analysis_results.csv", index=False)
            maps = root / "experiment" / "task" / "thinkahead_maps" / "exp_maps"
            (maps / "names_naming").mkdir(parents=True)
            map_data = {
                "nodes": [
                    {"ID": "Alice", "X": 0, "Y": 0, "reward": 0},
                    {"ID": "Bob", "X": 0, "Y": 1, "reward": 1},
                    {"ID": "Carol", "X": 0, "Y": 2, "reward": 0},
                ],
                "links": [
                    {"SOURCE": "Alice", "TARGET": "Bob"},
                    {"SOURCE": "Bob", "TARGET": "Carol"},
                    {"SOURCE": "Alice", "TARGET": "Carol"},
                ],
                "optimal_node_mapping": {"Alice": 0, "Bob": 1, "Carol": 2},
            }
            (maps / "names_naming" / "trial.json").write_text(
                json.dumps(map_data), encoding="utf-8"
            )
            contexts = pd.DataFrame([{
                "base_set": "people",
                "result_file": str(raw_result.relative_to(root)),
            }])
            usable, inventory = discover_performance_files(
                contexts, project_root=root, base_sets=("people",)
            )
            self.assertEqual(len(usable), 1)
            decisions, audit = extract_actual_thinkahead_decisions(
                usable, maps_root=maps, project_root=root
            )
            self.assertEqual(set(decisions["failure_type"]), {"", "strategic_unsolvable_move", "premature_stop"})
            self.assertEqual(int(decisions["planning_decision_correct"].sum()), 2)
            self.assertIn("input_context_words", decisions.columns)
            self.assertGreater(float(decisions["input_context_words"].max()), 0.0)
            self.assertIn("label_max_edit_similarity", decisions.columns)
            self.assertIn("label_prompt_repetitions", decisions.columns)
            self.assertIn("label_unrelated_graph_fraction", decisions.columns)
            self.assertIn("prior_path_repetition_count", decisions.columns)
            self.assertIn("prior_unrelated_path_fraction", decisions.columns)
            self.assertGreaterEqual(
                float(decisions["label_prompt_repetitions"].max()), 1.0
            )
            self.assertTrue(
                decisions["label_unrelated_graph_fraction"].between(0.0, 1.0).all()
            )
            geometry = pd.DataFrame([
                {
                    "set": "people", "item": item, "experiment_spread": 0.2,
                    "generic_spread": 0.5, "centroid_shift_cosine_distance": shift,
                    "cosine_energy_distance": 0.4, "cross_domain_knn_mixing": 0.3,
                }
                for item, shift in (("Alice", 0.4), ("Bob", 0.3), ("Carol", 0.2))
            ])
            item = aggregate_actual_item_performance(decisions, geometry, min_decisions=1)
            alice = item[item["item"].eq("Alice")].iloc[0]
            self.assertAlmostEqual(float(alice["planning_decision_accuracy"]), 1.0 / 3.0)
            self.assertFalse(audit.empty)


    def test_multiple_hypotheses_parallel_and_context_length(self):
        rows = []
        for item_index in range(20):
            shift = 0.1 + item_index * 0.01
            label_length = 2.0 + (item_index % 8)
            for condition_index, condition in enumerate(("c0", "c1", "c2")):
                context_words = 100.0 + 20.0 * condition_index + item_index
                rows.append({
                    "set": "people" if item_index < 10 else "numbers",
                    "item": f"item-{item_index}",
                    "item_key": f"item-{item_index}",
                    "analysis_condition": condition,
                    "planning_decision_accuracy": (
                        0.98 - 0.3 * shift - 0.002 * label_length
                        - 0.0002 * context_words
                    ),
                    "mean_reward_fraction": 0.9 - 0.2 * shift,
                    "task_success_rate": 0.8 - 0.1 * shift,
                    "solvability_preservation_rate": 0.95 - 0.2 * shift,
                    "centroid_shift_cosine_distance": shift,
                    "generic_spread": 0.5 + 0.01 * (item_index % 4),
                    "experiment_spread": 0.2 + 0.005 * (item_index % 3),
                    "relative_shift": shift / 0.5,
                    "cosine_energy_distance": shift + 0.1,
                    "cross_domain_knn_mixing": 0.4 - shift * 0.1,
                    "generic_minus_task_spread": 0.3,
                    "mean_label_char_length": label_length,
                    "mean_label_unique_char_ratio": 0.8,
                    "mean_label_max_edit_similarity": 0.2 + 0.01 * (item_index % 5),
                    "mean_label_prompt_occurrences": 3.0 + (item_index % 3),
                    "mean_label_prompt_repetitions": 2.0 + (item_index % 3),
                    "mean_label_prior_occurrences_before_definition": 1.0 + (item_index % 2),
                    "mean_label_prior_repetitions_before_definition": float(item_index % 2),
                    "mean_label_repeat_density_per_100_words": 1.5 + 0.1 * (item_index % 4),
                    "mean_label_mean_intermention_gap_words": 8.0 + item_index,
                    "mean_label_mention_span_words": 20.0 + item_index,
                    "mean_label_unrelated_graph_words": 60.0 + condition_index * 5.0,
                    "mean_label_unrelated_graph_fraction": 0.4 + 0.01 * (item_index % 5),
                    "mean_label_unrelated_prefix_words_before_definition": 20.0 + item_index,
                    "mean_label_distractor_labels_before_definition": 4.0 + (item_index % 3),
                    "mean_label_local_relevant_graph_fraction": 0.6 - 0.01 * (item_index % 5),
                    "mean_prior_path_repetition_count": float(item_index % 3),
                    "mean_prior_path_repetition_fraction": 0.05 * (item_index % 3),
                    "mean_prior_focal_visits": float(item_index % 2),
                    "mean_prior_unrelated_path_nodes": 1.0 + condition_index,
                    "mean_prior_unrelated_path_fraction": 0.2 + 0.05 * condition_index,
                    "mean_label_first_position_fraction": 0.05 + 0.01 * (item_index % 4),
                    "mean_input_context_words": context_words,
                    "mean_input_context_estimated_tokens": context_words * 1.3,
                })
        coefficients, models, correlations, ranking = analyse_multiple_hypotheses(
            pd.DataFrame(rows), permutations=12, jobs=2, seed=7
        )
        self.assertFalse(coefficients.empty)
        self.assertFalse(models.empty)
        self.assertFalse(correlations.empty)
        self.assertFalse(ranking.empty)
        self.assertIn("H10", set(models["hypothesis_id"]))
        self.assertIn("H16", set(models["hypothesis_id"]))
        self.assertIn("H17", set(models["hypothesis_id"]))
        self.assertIn("H20", set(models["hypothesis_id"]))
        self.assertTrue(models["fdr_q"].dropna().between(0.0, 1.0).all())
        self.assertEqual(set(models["parallel_jobs"]), {2})



    def test_confirmatory_join_preserves_numeric_items(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            condition = "gpt-4.1-2025-04-14|CoTStrategy|ordered|ids|1"
            common_decision = {
                "performance_condition": condition,
                "model": "gpt-4.1-2025-04-14",
                "strategy": "CoTStrategy",
                "graph_description_order": "ordered",
                "output_format": "ids",
                "task_desc_id": "1",
                "grid_size": "X5Y5",
                "depth_id": 1,
                "trial_id": "graph-1",
                "trial_instance": "trial-1",
                "decision_index": 0,
                "planning_decision_correct": 1.0,
                "is_first_failure": 0.0,
                "trial_success": 1.0,
                "trial_reward_fraction": 1.0,
                "total_rewards": 2,
                "path_length": 2,
                "origin_degree": 2,
            }
            specifications = [
                ("people", "Alice", "names_naming"),
                ("numbers", 7, "random_naming"),
            ]
            run_dirs = []
            for set_name, item, graph_naming in specifications:
                directory = root / set_name
                directory.mkdir()
                decision = pd.DataFrame([{
                    **common_decision,
                    "set": set_name,
                    "item": item,
                    "graph_naming": graph_naming,
                }])
                decision.to_csv(directory / "actual_thinkahead_decisions.csv", index=False)
                item_frame = pd.DataFrame([{
                    "set": set_name,
                    "item": item,
                    "item_key": f"{set_name}::{item}",
                    "performance_condition": condition,
                    "model": "gpt-4.1-2025-04-14",
                    "strategy": "CoTStrategy",
                    "graph_naming": graph_naming,
                    "graph_description_order": "ordered",
                    "output_format": "ids",
                    "task_desc_id": "1",
                    "grid_size": "X5Y5",
                    "depth_id": 1,
                    "n_decisions": 1,
                    "experiment_spread": 0.2,
                    "generic_spread": 0.5,
                    "generic_minus_task_spread": 0.3,
                }])
                item_frame.to_csv(
                    directory / "actual_thinkahead_item_condition_performance.csv",
                    index=False,
                )
                run_dirs.append(directory)

            decisions, trials, coverage = prepare_confirmatory_frames(
                run_dirs=run_dirs,
                run_labels=["people", "numbers"],
                models="gpt-4.1-2025-04-14",
                strategies="CoTStrategy",
                graph_namings="names_naming,random_naming",
                shared_sets="people,numbers",
                require_shared_conditions=True,
                match_grid_depth=True,
            )
            self.assertEqual(set(decisions["set"]), {"people", "numbers"})
            self.assertEqual(set(decisions["item"]), {"Alice", "7"})
            self.assertEqual(set(trials["set"]), {"people", "numbers"})
            self.assertFalse(coverage.empty)

    def test_confirmatory_condition_split_is_exact_and_deterministic(self):
        conditions = [f"condition-{index}" for index in range(20)]
        first = deterministic_condition_split(conditions, holdout_fraction=0.25, seed=9)
        second = deterministic_condition_split(conditions, holdout_fraction=0.25, seed=9)
        self.assertEqual(first["split"].tolist(), second["split"].tolist())
        self.assertEqual(int(first["split"].eq("validation").sum()), 5)
        self.assertEqual(int(first["split"].eq("development").sum()), 15)

    def test_confirmatory_glmm_and_holdout_use_task_spread(self):
        rng = np.random.default_rng(11)
        rows = []
        for set_name in ("people", "numbers"):
            for item_index in range(5):
                spread = 0.16 + 0.025 * item_index
                for condition_index in range(6):
                    for decision_index in range(3):
                        linear = 3.2 - 6.0 * spread - 0.15 * decision_index
                        probability = 1.0 / (1.0 + np.exp(-linear))
                        correct = float(rng.binomial(1, probability))
                        rows.append({
                            "set": set_name,
                            "item": f"{set_name}-{item_index}",
                            "item_key": f"{set_name}::{item_index}",
                            "graph_key": f"graph-{condition_index}",
                            "analysis_condition": f"condition-{condition_index}",
                            "experiment_spread": spread,
                            "generic_minus_task_spread": 0.6 - spread,
                            "planning_decision_correct": correct,
                            "first_failure": 1.0 - correct,
                            "origin_degree": 2.0,
                            "origin_is_reward": 0.0,
                            "decision_index": decision_index,
                            "total_rewards": 3.0,
                            "prior_path_nodes": decision_index,
                            "input_context_words": 120.0,
                            "label_unrelated_graph_fraction": 0.5,
                            "label_prior_occurrences_before_definition": 1.0,
                            "grid_size": "X5Y5",
                            "depth_id": 1,
                            "graph_description_order": "ordered",
                            "task_desc_id": "1",
                        })
        decisions = pd.DataFrame(rows)
        trial_rows = []
        for (set_name, item_key, condition), group in decisions.groupby(
            ["set", "item_key", "analysis_condition"]
        ):
            trial_rows.append({
                "trial_key": f"{set_name}|{item_key}|{condition}",
                "set": set_name,
                "graph_key": condition.replace("condition", "graph"),
                "analysis_condition": condition,
                "start_item_key": item_key,
                "task_success": float(group["planning_decision_correct"].all()),
                "mean_experiment_spread": float(group["experiment_spread"].mean()),
                "mean_spread_gap": float(group["generic_minus_task_spread"].mean()),
                "total_rewards": 3.0,
                "path_length": 3.0,
                "input_context_words": 120.0,
                "mean_origin_degree": 2.0,
                "mean_decision_index": 1.0,
                "grid_size": "X5Y5",
                "depth_id": 1,
            })
        trials = pd.DataFrame(trial_rows)
        fixed, variance, models = fit_confirmatory_glmms(
            decisions, trials, jobs=1, include_gap_sensitivity=True
        )
        self.assertFalse(fixed.empty)
        self.assertFalse(variance.empty)
        self.assertIn("primary_decision_accuracy_task_spread", set(models["model"]))
        primary = fixed[
            fixed["model"].eq("primary_decision_accuracy_task_spread")
            & fixed["is_primary_term"].eq(True)
        ]
        self.assertEqual(len(primary), 1)
        trial_gap = fixed[
            fixed["model"].eq("sensitivity_trial_success_spread_gap")
            & fixed["is_primary_term"].eq(True)
        ]
        self.assertEqual(trial_gap["term"].tolist(), ["z_spread_gap"])
        split = deterministic_condition_split(
            decisions["analysis_condition"], holdout_fraction=1 / 3, seed=4
        )
        validation = heldout_validation(decisions, trials, split)
        self.assertIn("task_spread_increment", set(validation["model"].dropna()))



if __name__ == "__main__":
    unittest.main()
