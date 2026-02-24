def split_text(text, chunk_size=300, overlap=50): # Split text into chunks of specified size with overlap

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks

