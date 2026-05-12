# from pypdf import PdfReader          # pypdf, not PyPDF2
# from google import genai             # google-generativeai 2025+
# import yaml
# import json
# import os

# CONFIG_PATH = "config.yaml"
# with open(CONFIG_PATH) as file:
#     data = yaml.load(file, Loader=yaml.FullLoader)
#     api_key = data['GEMINI_API_KEY']

# def get_pdf_data(fpath: str) -> str:
#     text = ""
#     pdf = PdfReader(fpath)
#     for page in pdf.pages:
#         page_text = page.extract_text()
#         if page_text:
#             text += page_text
#     return text

# def get_invoice_info_from_llm(invoice_text: str) -> dict:
#     client = genai.Client(api_key=api_key)

#     prompt = f"""Act as an expert in extracting information from medical invoices.
# Extract the 'disease' and the 'expense amount' from the invoice.
# Return ONLY valid JSON in this exact format: {{"disease": "", "expense": ""}}
# Do not include markdown, backticks, or any explanation.

# INVOICE DETAILS: {invoice_text}"""

#     try:
#         response = client.models.generate_content(
#             model="gemini-3-flash-preview",
#             contents=prompt,
#         )

#         raw = response.text.strip()
#         # Strip markdown fences if model adds them
#         raw = raw.replace("```json", "").replace("```", "").strip()
#         return json.loads(raw)
#     except Exception as e:
#         error_str = str(e)
#         if "503" in error_str or "UNAVAILABLE" in error_str:
#             raise Exception("Gemini API is temporarily unavailable due to high demand. Please try again later.")
#         if "JSONDecodeError" in str(type(e)):
#             raise Exception(f"Failed to parse API response as JSON: {e}")
#         raise Exception(f"Error extracting invoice information: {e}")

# if __name__ == '__main__':
#     bill_folder = "Bills"
#     bill_name = "MedicalBill1.pdf"
#     bill_path = os.path.join(bill_folder, bill_name)

#     if not os.path.exists(bill_path):
#         print(f"{bill_path} does not exist.")
#     else:
#         bill_text = get_pdf_data(bill_path)
#         invoice_details = get_invoice_info_from_llm(bill_text)
#         print(f"Disease: {invoice_details['disease']}")
#         print(f"Expense: {invoice_details['expense']}")