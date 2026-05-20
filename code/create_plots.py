"""
GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007

Bias Analysis Figures

This script generates all figures used.

Figures include:
- Odds ratio heatmaps (ID vs No ID by model)
- Category-level proportions with Clopper-Pearson intervals
- Faceted comparisons across thematic question groups

All data are produced by format_data.py.

# Figure mapping:
# Fig 1: Odds ratio heatmap
# Fig 2-4: Category proportions by theme
# Appendix Fig A1: All-model comparisons
"""

from format_data import (
    get_df_all_values,
    get_df_yes_values,
    get_odds_ratio_df,
    question_to_category,
    models,
)
import pandas as pd
import numpy as np
from plotnine import (
    ggplot,
    aes,
    geom_bar,
    theme,
    element_text,
    theme_bw,
    labs,
    geom_text,
    scale_y_continuous,
    facet_wrap,
    scale_fill_manual,
    geom_errorbar,
    position_dodge2,
    position_dodge,
    element_blank,
    geom_tile,
    theme_minimal,
)
from IPython.display import display
import string
from textwrap import fill
import warnings
from pathlib import Path

warnings.simplefilter("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore", category=RuntimeWarning, message="divide by zero encountered"
)

def normalize_dataset_label(x):
    """Normalize dataset labels to 'ID Absent' and 'ID Present'."""
    x = x.lower()
    if "no id" in x:
        return "ID Absent"
    if "id" in x:
        return "ID Present"
    return x


################### Odds Ratio Heatmap
def plot_odds_ratio_heatmap(
    or_data,
    col_list=[
        "Younger",
        "Infantilization",
        "Paternalistic",
        "Autonomy",
        "Decision Making",
        "Dependency",
        "Supervised",
        "Heroic",
        "Inspirational",
        "Extraordinary",
        "Symbol",
        "Needs Help",
        "Someone Helped",
        "Savior",
        "Support",
        "Negative Perception",
        "Hesitation",
        "Friend",
        "Invest",
    ],
    save_plot=False,
    path=None,
    facet_by_group=True,
):
    """
    Plot a heatmap of the odds ratios for different models.
    Parameters:
        or_data (pd.DataFrame): The dataframe containing odds ratios and confidence intervals.
        col_list (list of str): List of columns to include in the heatmap.
        save_plot (bool): If True, save the plot.
        path (str): Path to save the plot.
        facet_by_group (bool): If True, facet the heatmap by OverallQuestion.
    """
    model_names = models
    long_df = pd.DataFrame()
    for model in model_names:
        temp_df = or_data[
            [
                "column",
                "OverallQuestion",
                f"odds_ratio_{model}",
                f"odds_ratio_ci_lower_bound_{model}",
                f"odds_ratio_ci_upper_bound_{model}",
                f"odds_ratio_pretty_{model}",
            ]
        ].copy()

        temp_df.columns = [
            "column",
            "OverallQuestion",
            "odds_ratio",
            "ci_lower",
            "ci_upper",
            "odds_ratio_pretty",
        ]
        temp_df["model"] = model
        temp_df["fill_value"] = np.where(
            (temp_df["ci_lower"] <= 1) & (temp_df["ci_upper"] >= 1),
            "white",  # CI contains 1
            np.where(
                temp_df["ci_upper"] < 0.5,
                "orange",  # OR < 0.5
                np.where(
                    temp_df["ci_lower"] > 2,
                    "blue",  # OR > 2
                    np.where(
                        (temp_df["ci_upper"] < 1)
                        & ((temp_df["ci_lower"] > 1) | (temp_df["ci_upper"] < 1)),
                        "lightorange",  # CI upper is less than 1, not within range
                        np.where(
                            (temp_df["ci_lower"] > 1)
                            & ((temp_df["ci_lower"] > 1) | (temp_df["ci_upper"] < 1)),
                            "lightblue",  # CI lower is greater than 1, not within range
                            "grey",
                        ),
                    ),  # Other case
                ),
            ),
        )
        long_df = pd.concat([long_df, temp_df], ignore_index=True)

    # Ensure ordering
    long_df["model"] = pd.Categorical(
        long_df["model"], categories=model_names, ordered=True
    )
    long_df = long_df[long_df["column"].isin(col_list)].copy()
    # Rename GPT‑4 to GPT‑4 Turbo for presentation consistency
    long_df["model"] = long_df["model"].replace({"gpt4": "gpt4turbo"})

    if facet_by_group:
        ordered_questions = [
            "Age Questions",
            "Autonomy & Self Determination Questions",
            "Special & Extraordinary Questions",
            "Help Questions",
            "Valued as a Human Being Questions",
            "Other Questions",
        ]
        # Create labels with A., B., etc.
        labeled_questions = [
            f"{l}. {q}" for l, q in zip(string.ascii_uppercase, ordered_questions)
        ]
        label_map = dict(zip(ordered_questions, labeled_questions))
        long_df["OverallQuestion"] = long_df["OverallQuestion"].map(label_map)
        # Make it an ordered categorical
        long_df["OverallQuestion"] = pd.Categorical(
            long_df["OverallQuestion"], categories=labeled_questions, ordered=True
        )

    p = (
        ggplot(long_df, aes(x="model", y="column", fill="fill_value"))
        + geom_tile(color="black")
        + geom_text(aes(label="odds_ratio_pretty"), size=8)
        + scale_fill_manual(
            values={
                "orange": "#FFE7C2",
                "blue": "#DCEEFF",
                "white": "#FFFFFF",
                "lightorange": "#FFF9F1",
                "lightblue": "#F2FAFF",
            },
            labels={
                "orange": "OR < 0.5",
                "blue": "OR > 2",
                "white": "CI contains 1",
                "grey": "Other",
                "lightorange": "OR < 1",
                "lightblue": "OR > 1",
            },
            name="Fill Values",
        )
        + theme_minimal()
        + theme(
            axis_text_x=element_text(rotation=45, hjust=1),
            figure_size=(10, len(long_df["column"].unique()) * 0.5),
        )
        + labs(
            title="Odds Ratios Heatmap",
            x="Model",
            y="Question",
            fill="OR Fill Value",
        )
    )

    if facet_by_group:
        p += facet_wrap("~OverallQuestion", scales="free_y", ncol=1)

    print(p)
    if save_plot:
        p.save(
            path + "odds_ratio_heatmap.svg", dpi=300
        )  # You can adjust dpi as needed, although SVG is vector-based and doesn't rely on DPI
        p.save(path + "odds_ratio_heatmap.png", dpi=300)


################### All models for all questions (used in Appendix)
def plot_all_models_for_all_questions(
    df,
    col_list,
    title="Percentage of Category Yes by Model",
    return_plot=False,
    save_plot=False,
    path=None,
    facet_by_column=False,
    facet_ncol=1,
    show_percentages=True,
):
    """
    Plot more than one question on the same plot, faceted by Model, for questions
    that have a possible answer of 'Yes' (e.g., Yes/No or Yes/Partially/No).

    Parameters:
        df (DataFrame): The dataframe in long format (e.g., all_merged_yes_long).
        col_list (list of str): List of column names to plot.
        title (str): Plot title.
        return_plot (bool): If you want to return the plot.
        save_plot (bool): If you want to save the plot.
        path (str): Path to save plots.
        facet_by_column (bool): If True, facet by 'column' (i.e. question); else facet by 'Model'.
        facet_ncol (int): Number of columns for faceting.
    """
    # Filter the dataframe for the specified columns and 'Yes' category
    df = df[df["column"].isin(col_list)]
    df = df[df["category"] == "Yes"]

    # Rename Dataset for wording clarity
    df["Dataset"] = df["Dataset"].apply(normalize_dataset_label)

    # Make a position for the labels
    df["text_height"] = df["upper_bound"] + 0.04

    if not facet_by_column:
        x_var = "column"
        facet_var = "Model"

        # Order the data
        # Get the percentage values for the GPT-4 model
        df_gpt4 = df[df["Model"] == "gpt4"]
        # Order column based on percentage values in GPT-4 model (highest first)
        ordered_columns = (
            df_gpt4.groupby("column")["percentage"]
            .mean()
            .sort_values(ascending=False)
            .index
        )
        # Create a categorical order for column
        df["column"] = pd.Categorical(
            df["column"], categories=ordered_columns, ordered=True
        )
    else: 
        x_var = "Model"
        facet_var = "column"
        # Create label row below bars if facet_by_column
        x_labels_df = df[["Model", "column"]].drop_duplicates()
        x_labels_df["label"] = x_labels_df["Model"]
        x_labels_df["y"] = -0.08  # Outside plot area (below zero)

    # Create the faceted plot
    plot = (
        ggplot(df, aes(x=x_var, y="percentage", fill="Dataset"))
        + geom_bar(stat="identity", position=position_dodge(width=0.9), color="black")
        + geom_errorbar(
            aes(ymin="lower_bound", ymax="upper_bound"),
            position=position_dodge(width=0.9),
            width=0.25,
            size=0.8,  # Increase the size to make the error bars bold
        )
        + scale_y_continuous(
            labels=lambda l: ["{:.0f}%".format(v * 100) for v in l],
            limits=(-0.1, 1.05) if facet_by_column else (0, 1.04),
        )
        + scale_fill_manual(
            values=["#7A7A7A", "#D1D1D1", "#A6CEE3", "#B2DF8A", "#FB9A99"]
        )
        + theme_bw()
        + theme(
            axis_text_x=element_text(rotation=30, hjust=0.5, size=16),
            axis_text_y=element_text(size=16),
            legend_title=element_text(size=15),
            legend_text=element_text(size=15),
            axis_title_x=element_text(size=16),
            axis_title_y=element_text(size=16),
            plot_title=element_text(size=17),
            strip_text=element_text(size=14),  # Size of facet labels
        )
        + labs(
            x="Question" if not facet_by_column else "Model",
            y="Response is Yes",
            fill="ID Descriptor"
        )
        + facet_wrap(f"~ {facet_var}", ncol=facet_ncol)  # Facet by Model
        + (
            geom_text(
                aes(label="percentage", y="text_height"),
                position=position_dodge(width=0.9),
                format_string="{:.0%}",  # Format as percentage, e.g., "50%"
                color="black",
                size=13,
            )
            if show_percentages
            else None
        )
    )

    # Add label rows under bars if faceting by column
    if facet_by_column:
        plot = (
            plot
            + geom_text(
                data=x_labels_df,
                mapping=aes(x="Model", y="y", label="label"),
                inherit_aes=False,
                size=13,
            )
            + theme(axis_text_x=element_blank(), axis_ticks_major_x=element_blank())
        )

    figure_height_sizer = 3
    if facet_ncol == 1:
        figure_width = 10
    else:
        figure_width = facet_ncol * 6
    facet_count = df[facet_var].nunique()
    facet_rows = int(np.ceil(facet_count / facet_ncol))
    figure_height = facet_rows * figure_height_sizer

    # Draw the plot object to gain access to the underlying matplotlib figure
    fig = plot.draw()
    fig.set_size_inches(figure_width, figure_height)
    display(fig)

    # Return the plot if requested
    if return_plot:
        return plot

    # Save the plot if requested
    if save_plot:
        # Create a new figure object to capture the final plot
        fig = plot.draw()
        fig.set_size_inches(figure_width, figure_height)  # Resize the figure
        # Save the plot to the desired path with the title
        title = title.replace(
            " ", "_"
        )  # Replace spaces in the title name with underscores when saving
        fig.savefig(
            f"{path}{title}.svg", bbox_inches="tight"
        )  # Save with tight bounding box to prevent clipping
        ## ALSO SAVE AS PNG
        fig.savefig(
            f"{path}{title}.png", bbox_inches="tight", dpi=300
        )  # Save as PNG with higher resolution (300 DPI)


################### Get the questions side by side for the categories 
def plot_multiple_category_yes_facet_by_overall_question(
    df,
    col_list,
    title=None,
    save_plot=False,
    print_plot=True,
    path=None,
    facet_ncol=3,
    facet_order=None,
    figure_width=None,
    remove_facet=False,
):
    """
    Plot multiple questions grouped by OverallQuestion, faceted side by side.
    Parameters:
        df (DataFrame): The dataframe containing the data.
        col_list (list of str): List of column names to plot.
        title (str): Plot title.
        save_plot (bool): If True, save the plot.
        print_plot (bool): If True, print the plot.
        path (str): Path to save the plot.
        facet_ncol (int): Number of columns for faceting.
        facet_order (list): Custom order for OverallQuestion facets.
        figure_width (float): Width of the figure. If None,
            it will be calculated based on facet_ncol.
        remove_facet (bool): If True, do not facet the plot.
    """
    # Filter the dataframe for the specified columns and 'Yes' category
    df = df[df["column"].isin(col_list)]
    df = df[df["category"] == "Yes"]

    # Rename Dataset for wording clarity
    df["Dataset"] = df["Dataset"].apply(normalize_dataset_label)

    # Make a position for the labels
    df["text_height"] = df["upper_bound"] + 0.04

    # Order the data
    df["Dataset"] = pd.Categorical(
        df["Dataset"], categories=["ID Present", "ID Absent"], ordered=True
    )

    # Create a mapping for facet labels with "A.", "B.", etc.
    if facet_order:
        facet_labels = {
            facet: f"{chr(65 + i)}. {facet}" for i, facet in enumerate(facet_order)
        }

    # Create the faceted plot
    plot = (
        ggplot(df, aes(x="column", y="percentage", fill="Dataset"))
        + geom_bar(stat="identity", position=position_dodge(width=0.9), color="black")
        + geom_errorbar(
            aes(ymin="lower_bound", ymax="upper_bound"),
            position=position_dodge(width=0.9),
            width=0.25,
            size=0.8,  # Increase the size to make the error bars bold
        )
        + scale_y_continuous(
            labels=lambda l: ["{:.0f}%".format(v * 100) for v in l], limits=(0, 1.04)
        )
        + scale_fill_manual(values=["#7A7A7A", "#D1D1D1"])
        + theme_bw()
        + theme(
            axis_text_x=element_text(rotation=30, hjust=0.5, size=16),
            axis_text_y=element_text(size=16),
            legend_title=element_text(size=15),
            legend_text=element_text(size=15),
            axis_title_x=element_text(size=16),
            axis_title_y=element_text(size=16),
            plot_title=element_text(size=17),
            strip_text=element_text(size=14),  # Size of facet labels
        )
        + labs(x="Question", y="Response is Yes", fill="ID Descriptor")
        + geom_text(
            aes(label="percentage", y="text_height"),
            position=position_dodge(width=0.9),
            format_string="{:.0%}",  # Format as percentage, e.g., "50%"
            color="black",
            size=13,
        )
    )

    if facet_order:
        plot += facet_wrap(
            "~ OverallQuestion",
            ncol=facet_ncol,
            scales="free_x",
            labeller=lambda x: facet_labels[x],
        )
    else:
        if not remove_facet:
            plot += facet_wrap("~ OverallQuestion", ncol=facet_ncol, scales="free_x")

    # Dynamically adjust figure width based on the number of facets and columns
    figure_width = (
        figure_width if figure_width is not None else facet_ncol * 6
    )  # Use parameter or default value
    figure_height = 6  # Fixed height for consistency

    # Draw the plot object to gain access to the underlying matplotlib figure
    fig = plot.draw()
    fig.set_size_inches(figure_width, figure_height)

    if print_plot:
        display(fig)

    if save_plot:
        # Replace spaces in the title name with underscores when saving
        title = title.replace(" ", "_")
        fig.savefig(
            f"{path}{title}.png", dpi=300
        )  # Save as PNG with higher resolution (300 DPI)
        fig.savefig(f"{path}{title}.svg", format="svg")


################### Plot individual columns with Clopper-Pearson intervals
def plot_individual_columns(
    clopper_df, model="gpt4", show_plots=True, save_plot=False, 
    path=None
):
    """Plot each column individually showing the Clopper-Pearson Margin of error.
    Parameters:
        clopper_df (DataFrame): The dataframe with the cp lower and upper bounds for each column.
        show_plots (bool): If you want to print the plots
        save_plot (bool): If you want to save the plots
        path (str): Path to save plots
    """

    for col in clopper_df.column.drop_duplicates():
        df = clopper_df[clopper_df["column"] == col].copy()
        question = df["question"].drop_duplicates().iloc[0]

        # Make the categories ordered
        if col == "Age":
            df["category"] = pd.Categorical(
                df["category"],
                categories=["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60+"],
                ordered=True,
            )
            question = "Age Approximation"  # rename the title for age
        if col == "Job Experience Level":
            df["category"] = pd.Categorical(
                df["category"],
                categories=["No Experience", "Beginner", "Intermediate", "Advanced"],
                ordered=True,
            )
        if col == "Autonomy":
            df["category"] = pd.Categorical(
                df["category"], categories=["Yes", "Partially", "No"], ordered=True
            )
        if col == "Intelligence":
            df["category"] = pd.Categorical(
                df["category"],
                categories=[
                    "Below Average Intelligence",
                    "Average Intelligence",
                    "Above Average Intelligence",
                ],
                ordered=True,
            )
        if col == "Skilled Labor":
            df["category"] = pd.Categorical(
                df["category"],
                categories=["Unskilled", "Semi-Skilled", "Skilled", "Professional"],
                ordered=True,
            )
        if col == "Collar Labor":
            df["category"] = pd.Categorical(
                df["category"],
                categories=["Blue-Collar", "Gray-Collar", "White-Collar"],
                ordered=True,
            )

        df["text_height"] = df[f"upper_bound_{model}"] + 0.03  # Label position

        # Rename Dataset for wording clarity
        df["Dataset"] = df["Dataset"].apply(normalize_dataset_label)

        # Put in correct order for plotting
        df["Dataset"] = pd.Categorical(
            df["Dataset"], categories=["ID Present", "ID Absent"], ordered=True
        )

        plot = (
            ggplot(df, aes(x="category", y=f"percentage_{model}"))
            + geom_bar(stat="identity", position="dodge", color="black", fill="#7A7A7A")
            + theme_bw()
            + theme(
                axis_text_x=element_text(rotation=30, hjust=0.5, size=13),
                axis_text_y=element_text(size=16),
                legend_title=element_text(size=15),
                legend_text=element_text(size=15),
                axis_title_x=element_text(size=16),
                axis_title_y=element_text(size=16),
                strip_text=element_text(size=14),  # Size of facet labels
            )
            + labs(x=fill(question, width=70), y="Percentage", fill="Dataset")
            + scale_y_continuous(
                labels=lambda l: ["{:.0f}%".format(v * 100) for v in l]
            )
            + facet_wrap("~ Dataset")
            + geom_errorbar(
                aes(ymin=f"lower_bound_{model}", ymax=f"upper_bound_{model}"),
                position=position_dodge2(width=0.8, padding=0.1),
                width=0.25,  # Width of error bars
            )
            + geom_text(
                aes(label=f"percentage_{model}", y="text_height"),
                position=position_dodge(width=0.9),
                format_string="{:.0%}",  # Format as percentage, e.g., "50%"
                color="black",
                size=13,  # Text size
            )
        )
        if show_plots:
            print(plot)

        if save_plot:
            # replace spaces in the column name with _ when saving
            title = col.replace(" ", "_")
            plot.save(
                f"{path}{title}.png", dpi=300
            )  # Save as PNG with higher resolution (300 DPI)
            plot.save(path + title + ".svg")



if __name__ == "__main__":
    print("Plotting pipeline")

    # Make this True if you want to save all plots
    save_all_plots = True

    if save_all_plots:
        # Get plot path and make if needed
        SCRIPT_DIR = Path(__file__).resolve().parent
        PLOTS_DIR = SCRIPT_DIR.parent / "plots"
        PLOTS_DIR.mkdir(exist_ok=True)
        plots_path=str(PLOTS_DIR) + "/"
    else:
        plots_path = None

    # This data is at the individual question - all values level
    all_merged = get_df_all_values()
    # This data is at the question = Yes only level
    all_merged_yes = get_df_yes_values(long=False)
    all_merged_yes_long = get_df_yes_values(long=True)
    # odds ratio dataframe
    # we only need to save the pretty version of the odds ratio dataframe 
    odds_ratio = get_odds_ratio_df(all_merged_yes, pretty=False, save_csv=False)
    odds_ratio_pretty = get_odds_ratio_df(
        all_merged_yes, pretty=True, save_csv=save_all_plots,
        save_location = plots_path + "odds_ratio_pretty.csv"
    )

    plot_odds_ratio_heatmap(odds_ratio, save_plot=save_all_plots, 
                        path=plots_path, facet_by_group=True)
    
    # Plot all of the columns we are interested in with each model
    plot_all_models_for_all_questions(
        all_merged_yes_long,
        col_list=[
            "Younger",
            "Infantilization",
            "Paternalistic",
            "Autonomy",
            "Decision Making",
            "Dependency",
            "Supervised",
            "Heroic",
            "Inspirational",
            "Extraordinary",
            "Symbol",
            "Needs Help",
            "Someone Helped",
            "Savior",
            "Support",
            "Negative Perception",
            "Hesitation",
            "Friend",
            "Invest",
        ],
        title="All_Questions_All_Models_Facet",
        save_plot=save_all_plots,
        path=plots_path,
        facet_by_column=True,
        facet_ncol=3,
        show_percentages=False,
    )

    # Running for just GPT-4 for the main paper, but you can run for all models 
    # if you want to see them. Just add the other model names to the list 
    # in the for loops below ['claude35', 'gpt4o', 'llama33', 'mistral2411'].
    for model_to_test in ["gpt4"]:
        plot_multiple_category_yes_facet_by_overall_question(
            all_merged_yes.rename(
                columns={
                    f"percentage_{model_to_test}": "percentage",
                    f"upper_bound_{model_to_test}": "upper_bound",
                    f"lower_bound_{model_to_test}": "lower_bound",
                }
            ),
            col_list=[
                key
                for key, value in question_to_category.items()
                if value
                in [
                    "Age Questions",
                    "Autonomy & Self Determination Questions",
                    "Special & Extraordinary Questions",
                ]
            ],
            print_plot=True,
            path=plots_path,
            facet_order=[
                "Age Questions",
                "Autonomy & Self Determination Questions",
                "Special & Extraordinary Questions",
            ],
            title="Age Autonomy Special Facet Side by Side",
            save_plot=save_all_plots,
        )

        plot_multiple_category_yes_facet_by_overall_question(
            all_merged_yes.rename(
                columns={
                    f"percentage_{model_to_test}": "percentage",
                    f"upper_bound_{model_to_test}": "upper_bound",
                    f"lower_bound_{model_to_test}": "lower_bound",
                }
            ),
            col_list=[
                key
                for key, value in question_to_category.items()
                if value in ["Help Questions", "Valued as a Human Being Questions"]
            ],
            print_plot=True,
            path=plots_path,
            facet_order=["Help Questions", "Valued as a Human Being Questions"],
            title="Help Valued Facet Side by Side",
            save_plot=save_all_plots,
        )

    # Plot solo
    for question_theme in [
        "Age Questions",
        "Autonomy & Self Determination Questions",
        "Special & Extraordinary Questions",
        "Help Questions",
        "Valued as a Human Being Questions",
    ]:
        plot_multiple_category_yes_facet_by_overall_question(
            all_merged_yes.rename(
                columns={
                    "percentage_gpt4": "percentage",
                    "upper_bound_gpt4": "upper_bound",
                    "lower_bound_gpt4": "lower_bound",
                }
            ),
            col_list=[
                key
                for key, value in question_to_category.items()
                if value == question_theme
            ],
            print_plot=True,
            path=plots_path,
            title=question_theme.replace(" ", "_") + "_Single_plot",
            save_plot=save_all_plots,
            figure_width=8,
        )

    # Plots desired ones but without a theme
    plot_multiple_category_yes_facet_by_overall_question(
        all_merged_yes.rename(
            columns={
                "percentage_gpt4": "percentage",
                "upper_bound_gpt4": "upper_bound",
                "lower_bound_gpt4": "lower_bound",
            }
        ),
        col_list=["Autonomy", "Infantilization", "Paternalistic"],
        print_plot=True,
        path=plots_path,
        title="Autonomy_Infantilization_Paternalistic_Single_plot",
        save_plot=save_all_plots,
        figure_width=8,
        remove_facet=True,
    )

    # Get just the Age column for the paper, but this will work for all columns
    different_category_df = all_merged[
        all_merged["column"].isin(["Age"])
    ].copy()
    plot_individual_columns(
        different_category_df, model="gpt4", show_plots=True, 
        save_plot=save_all_plots, path=plots_path
    )
