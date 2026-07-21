# PyMUPDF Extraction Observation

1. PyMuPDF works very well on clean digital PDFs.
- As confirmed by the PDF outputs, PyMuPDF accurately extracted the main body text, headings, bullet points, numbers, dates, and accented characters from both English and French reports.

2. PyMuPDF handles normal bilingual text reasonably well, but it linearizes the page.
- Based on the PDF extraction, PyMuPDF successfully captured both English and French content from a bilingual two-column notice. However, the layout was flattened into a single reading sequence rather than preserving the original column structure. The English section appears first, followed by the French section. While this is still useful for search and retrieval tasks, the original visual formatting is lost.

3. PyMuPDF struggles with table structure.
- The extracted PDF output shows that while PyMuPDF captures table text values, it does not preserve the table layout. Column headers may merge (eg Transaction dateSupplier / bénéficiaire), and rows are flattened into sequential lines. This makes it difficult to interpret relationships between columns and rows without additional processing.

4. PyMuPDF extracts form fields, but it does not fully preserve form layout.
- The PDF confirms that PyMuPDF can extract form field labels and values such as organization name, project title, contact details, and requested amounts. However, structural elements like checkboxes are simplified into plain text (eg X Research, X Public engagement). While the information is retained, the visual layout and structure of the form are not preserved.

5. It can handle long documents well

6. It can extract roatated text from digital pdf as long as it contains a usable text layer

7. PyMuPDF CANNOT read scanned documents at all