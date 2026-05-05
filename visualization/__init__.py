# -*- coding: utf-8 -*-
# visualization module
from .plot_routes import plot_solution_routes, plot_multiple_solutions
from .plot_pareto import (plot_pareto_front, plot_convergence, plot_comparison,
                          plot_convergence_from_history, plot_dual_axis_convergence,
                          calculate_hypervolume, plot_hypervolume_convergence,
                          plot_adaptive_params, plot_full_analysis)
from .plot_experiment import plot_experiment_comparison, load_experiment_csv
from .generate_viz import (generate_all_figures, save_solutions_to_text,
                           format_solution_routes, print_pareto_summary)

__all__ = ['plot_solution_routes', 'plot_multiple_solutions',
           'plot_pareto_front', 'plot_convergence', 'plot_comparison',
           'plot_convergence_from_history', 'plot_dual_axis_convergence',
           'calculate_hypervolume', 'plot_hypervolume_convergence',
           'plot_adaptive_params', 'plot_full_analysis',
           'plot_experiment_comparison', 'load_experiment_csv',
           'generate_all_figures', 'save_solutions_to_text',
           'format_solution_routes', 'print_pareto_summary']
