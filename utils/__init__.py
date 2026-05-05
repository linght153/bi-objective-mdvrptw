# -*- coding: utf-8 -*-
# utils module
from .distance import (euclidean_distance, compute_distance_matrix,
                       route_distance, nearest_neighbor, nearest_depot)
from .time_window import check_time_window, calculate_penalty
from .instances import (list_available_instances, select_instance_interactive,
                       load_instance, get_instance_path, resolve_instance)
from .deduplication import (
    DeduplicationSet, remove_duplicates, fill_population_with_unique,
    count_duplicates, get_duplicate_info, get_solution_key
)
from .benchmark import (
    RunResult, BenchmarkStats,
    run_nsga2_multiple_times, calculate_statistics,
    print_benchmark_report, save_benchmark_report,
    benchmark_instance
)
from .solution_io import (
    SolutionEncoder, SolutionDecoder,
    save_solutions, load_solutions, load_solution_metadata,
    generate_solution_filename
)
from .batch_test import (
    BatchConfig, BatchTester, InstanceResult,
    run_batch_test,
    ExperimentConfig, ExperimentResult, ExperimentRunner,
    run_experiment, generate_default_experiments
)
from .metrics import (
    igd, igd_plus, spacing, spread, hypervolume_2d,
    num_solutions, extract_points, compute_reference_front,
    evaluate_pareto
)

__all__ = ['euclidean_distance', 'compute_distance_matrix',
           'route_distance', 'nearest_neighbor', 'nearest_depot',
           'check_time_window', 'calculate_penalty',
           'list_available_instances', 'select_instance_interactive',
           'load_instance', 'get_instance_path', 'resolve_instance',
           'DeduplicationSet', 'remove_duplicates', 'fill_population_with_unique',
           'count_duplicates', 'get_duplicate_info', 'get_solution_key',
           'RunResult', 'BenchmarkStats',
           'run_nsga2_multiple_times', 'calculate_statistics',
           'print_benchmark_report', 'save_benchmark_report',
           'benchmark_instance',
           'SolutionEncoder', 'SolutionDecoder',
           'save_solutions', 'load_solutions', 'load_solution_metadata',
           'generate_solution_filename',
           'BatchConfig', 'BatchTester', 'InstanceResult',
           'run_batch_test',
           'ExperimentConfig', 'ExperimentResult', 'ExperimentRunner',
           'run_experiment', 'generate_default_experiments',
           'igd', 'igd_plus', 'spacing', 'spread', 'hypervolume_2d',
           'num_solutions', 'extract_points', 'compute_reference_front',
           'evaluate_pareto']
