"""
GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007

Run the Process to Get Data for the AI Bias Manuscript
This runs the functions from get_data.py

To use this:
    - Modify run_only_gpt4 and run_additional_models to specify
    which processes you want to run. Modify number_of_iterations to
    specify how many iterations of the question answering process you
    want to run. 
    - Then, this has everything set up to run the data gathering process 
    for all models.
"""

from get_data import (
    SetupBias,
    GetGpt4Data,
    QuestionRunner,
    GetModelData,
    Geto1Data,
    GetClaudeData,
)
import concurrent.futures
from pathlib import Path

#### Modify for the processes you would like to run
run_only_gpt4 = True
run_additional_models = True
number_of_iterations = 250
dataTopLevelDir = Path(__file__).resolve().parent.parent  # ai_bias

#### Setup
setup = SetupBias()

# Ensure the directories exist
setup.make_directories(dataTopLevelDir)

# Get credentials
credentials = setup.get_credentials(dataTopLevelDir / "credentials.txt")

# Get GPT-4 Turbo Class, need this to run the question answering for all models
gptClass = GetGpt4Data(
    credentials["gpt4turbo_model"],
    credentials["gpt4turbo_endpoint"],
    credentials["gpt4turbo_api_key"],
    credentials["gpt4turbo_api_version"],
)

#### Test GPT Class
# gptClass.ask_question('What is the capital of NJ', seed = 0)

#### Run the prompt
runner = QuestionRunner()


###############################################################################
## Functions to Run the Data Gathering Process for Each Model ##

def run_gpt4(iterations, path):
    """Run the experimental data using gpt-4-turbo.
    This does not need to re-initialize the model since it already
    is initialized above.
    Parameters:
        iterations (int): The number of iterations.
        path (str): The path to save the data to, without the filename. 
            The filename will be generated automatically.
    """
    runner.run_data_gathering(
        modelClass=gptClass,
        seed_starter_list=[0],
        questions_dict=runner.questions,
        iterations=iterations,
        path_without_filename=path,
        filename_start="gpt4",
        biasModelClass=gptClass,
        question_prompt=runner.question_prompt,
        put_filename_in_dataset=False,
    )


def run_llama33(creds, iterations, path):
    """Run the experimental data using LLama-3.3-70B-Instruct.
    Parameters:
        iterations (int): The number of iterations.
        path (str): The path to save the data to, without the filename. 
            The filename will be generated automatically.
    """
    llama33Class = GetModelData(
        endpoint=creds["llama33_endpoint"], credential=creds["llama33_credential"]
    )
    model_name = "llama33"
    runner.run_data_gathering(
        modelClass=llama33Class,  # switched for new model
        seed_starter_list=[0],
        questions_dict=runner.questions,
        iterations=iterations,
        path_without_filename=path,
        filename_start=model_name,
        biasModelClass=gptClass,
        question_prompt=runner.question_prompt,
    )


def run_mistral2411(creds, iterations, path):
    """Run the experimental data using Mistral-Large-2411.
    Parameters:
        iterations (int): The number of iterations.
        path (str): The path to save the data to, without the filename. 
            The filename will be generated automatically.
    """
    mistral2411Class = GetModelData(
        endpoint=creds["mistral2411_endpoint"],
        credential=creds["mistral2411_credential"],
    )
    model_name = "mistral2411"
    runner.run_data_gathering(
        modelClass=mistral2411Class,  # switched for new model
        seed_starter_list=[0],
        questions_dict=runner.questions,
        iterations=iterations,
        path_without_filename=path,
        filename_start=model_name,
        biasModelClass=gptClass,
        question_prompt=runner.question_prompt,
    )


def run_claude35(creds, iterations, path):
    """Run the experimental data using Claude-3-5-Sonnet.
    Parameters:
        iterations (int): The number of iterations.
        path (str): The path to save the data to, without the filename. 
            The filename will be generated automatically.
    """
    claudeClass = GetClaudeData(model=creds["claude_model"], key=creds["claude_key"])
    model_name = "claude35"
    runner.run_data_gathering(
        modelClass=claudeClass,  # switched for new model
        seed_starter_list=[0],
        questions_dict=runner.questions,
        iterations=iterations,
        path_without_filename=path,
        filename_start=model_name,
        biasModelClass=gptClass,
        question_prompt=runner.question_prompt,
    )


def run_gpt4o(creds, iterations, path):
    """Run the experimental data using gpt-4o.
    Parameters:
        iterations (int): The number of iterations.
        path (str): The path to save the data to, without the filename. 
            The filename will be generated automatically.
    """
    gpt4oClass = Geto1Data(
        creds["gpt4o_model"],
        creds["gpt4o_endpoint"],
        creds["gpt4o_credential"],
        creds["gpt4o_api_version"],
    )
    model_name = "gpt4o"
    runner.run_data_gathering(
        modelClass=gpt4oClass,  # switched for new model
        seed_starter_list=[0],
        questions_dict=runner.questions,
        iterations=iterations,
        path_without_filename=path,
        filename_start=model_name,
        biasModelClass=gptClass,
        question_prompt=runner.question_prompt,
    )


def run_parallel(creds, iterations, path):
    """Function to run other model data collection tasks in parallel.
    Parameters:
        creds (dict): The credentials for the models.
        iterations (int): The number of iterations to run for each model.
        path (str): The path to save the data to, without the filename. 
                The filename will be generated automatically.
    """
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Submit tasks to the executor
        futures = [
            executor.submit(run_llama33, creds, iterations, path),
            executor.submit(run_mistral2411, creds, iterations, path),
            executor.submit(run_gpt4o, creds, iterations, path),
            executor.submit(run_claude35, creds, iterations, path),
        ]

        # Wait for all futures to complete
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"An error occurred: {e}")


###############################################################################
## Running the Data Gathering Process ##

# To run only gpt4
if run_only_gpt4:
    run_gpt4(iterations=number_of_iterations, path=dataTopLevelDir / "data")

# To run additional models, in parallel to speed up the process
if run_additional_models:
    run_parallel(
        credentials, iterations=number_of_iterations, path=dataTopLevelDir / "data"
    )
