# ClaimTrackr 🏥💼


A cutting-edge web application for automated medical bill extraction and insurance claim processing, leveraging AI to streamline healthcare administration.

## 🌟 Features

- **Intelligent Bill Extraction**: Uses Google Gemini AI to accurately extract disease information and expense amounts from medical invoices
- **FastAPI Backend**: High-performance, asynchronous API built with FastAPI for robust and scalable processing
- **Modern Web Interface**: Responsive UI built with Tailwind CSS and Jinja2 templates
- **PDF Processing**: Seamless handling of PDF documents using PyPDF2
- **Vector Search Integration**: Powered by LangChain and FAISS for advanced document processing
- **Real-time Processing**: Instant results with efficient AI model integration
- **Exclusion Handling**: Built-in logic for handling general insurance exclusions

## 🚀 Tech Stack

- **Backend**: FastAPI, Python 
- **AI/ML**: Google Gemini AI, LangChain, FAISS
- **Frontend**: HTML5, Tailwind CSS, Jinja2
- **Document Processing**: PyPDF2
- **Configuration**: YAML
- **Deployment**: Ready for Docker/Uvicorn

## 📋 Prerequisites

- Python 
- Google Gemini API key
- Virtual environment (recommended)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ClaimTrackr.git
   cd ClaimTrackr
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API key**
   - Update `config.yaml` with your Google Gemini API key:
     ```yaml
     GEMINI_API_KEY: "your-api-key-here"
     ```
   - ⚠️ **Security Note**: Never commit API keys to version control. Consider using environment variables in production.

5. **Run the application**
   ```bash
   uvicorn main:app --reload
   ```

6. **Access the application**
   - Open your browser and navigate to `http://127.0.0.1:8000`

## 📖 Usage

1. **Upload Medical Bills**: Use the web interface to upload PDF invoices
2. **AI Processing**: The system automatically extracts disease and expense information
3. **Review Results**: View processed claims with extracted data
4. **Export/Integrate**: Results can be exported or integrated with existing claim systems

### API Endpoints

- `GET /`: Main application interface
- `POST /upload`: Upload and process bill documents
- `GET /results`: View processing results

## 🏗️ Project Structure

```
ClaimTrackr/
├── main.py                 # FastAPI application entry point
├── config.yaml            # Configuration file
├── BillExtraction/
│   └── bill_extraction.py # AI-powered bill extraction logic
├── templates/             # Jinja2 HTML templates
│   ├── index.html
│   ├── result.html
│   └── trial.html
└── requirements.txt       # Python dependencies
```

## 🤝 Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Google Gemini AI for powerful language processing
- FastAPI community for excellent documentation and tools
- LangChain for seamless AI integration

## 📞 Contact

For questions or support, please open an issue on GitHub or reach out to the maintainers.

---

**Built with ❤️ for efficient healthcare administration**