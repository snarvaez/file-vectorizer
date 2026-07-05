# Project Title: Voyage-Context-4 File Embedder and Chunker

This is a command-line tool written in Python that processes a specified local directory, utilizes the `voyage-context-4` embedding model to embed and chunk data, and uploads the results to a MongoDB Atlas cluster.

## Table of Contents
1. [Installation](#installation)
2. [Usage](#usage)
3. [Environment Variables](#environment-variables)
4. [Dependencies](#dependencies)
5. [Contributing](#contributing)
6. [License](#license)

## Installation
To get started, follow these steps:

1. Clone the repository: `git clone https://github.com/snarvaez/file-vectorizer.git`
2. Navigate to the project directory: `cd file-vectorizer`
3. Install the required packages: `pip install -r requirements.txt`

## Usage
Run the script from the command line with the following format:
```
python main.py --directory /path/to/your/directory --atlas-uri your_mongodb_atlas_connection_string --database data --collection files --model voyage-context-4
```
Replace `/path/to/your/directory` with the path to the directory you wish to process. The other arguments are optional and use default values as specified in the .env file (see below).

## Environment Variables
The project uses a .env file for configuration. You'll need to set up the following variables:
- `DIRECTORY`: Directory to process
- `ATLAS_URI`: Atlas cluster connection string
- `DATABASE`: Database to use (default is "data")
- `COLLECTION`: Collection to use (default is "files")
- `MODEL`: Embedding model to use (default is "voyage-context-4")

## Dependencies
The project depends on the following libraries:
- spacy
- pymongo
- numpy
- openai
- tqdm

## Contributing
Pull requests are welcome! If you find a bug or have a feature enhancement idea, please open an issue first to discuss potential solutions.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.