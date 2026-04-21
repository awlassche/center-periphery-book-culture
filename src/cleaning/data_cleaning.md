# Cleaning procedure

## Manual cleaning
- Aligning author names and titles
- If a title without author does also appear with author: take the author name
- If an author does not have a full name but other books in the same genre have a full name of the author: copy the author

## Automatic cleaning
- Titles shorter than 7 characters with no author, and no clear indication of what the book is about, were removed
- Fuzzy matching on titles with missing authors when there are versions of similar titles with author name (only when there are not multiple possible authors)
- Auto-check of singletons, so single titles without author, and for which the title does not fuzzy match with any other title
- If a title without author is mentioned 10 times or less, and there is no fuzzy matching with another title in the dataset, it is autochecked
- Auto-check titles without author, but that appear with many different authors whose names are dissimilar (Verdenshistorie)
- When a title has a last-name author, verify whether we can auto-fill the first name or initials, based on other occurrences of the title that already have a full author name. If so, make the background of the first-name cell pink, and write 'auto-check' in the check column
- When a certain author has 3 or more auto-checked or checked titles, auto-check the other appearances of that author (full match)
- Autocheck singletons that do have an author name
- Automatically extract author last name from beginning of the title, by searching whether that name appears in the column with last_name. Make the background of 'last_name' purple
- Get a list with long titles (more than X tokens) with different authors, because there we might to just want to pick one author name since it refers to the same publication with various editors --> some manual editing, and then using the result to 'clean' author names
- Get a list with non-author titles that have ambiguous authors
- Find author names that refer to the same person (H. C. Andersen vs Hans Christian Andersen), and merge
- Try run list_long_titles_multi_author.py with less tokens (4 or 3)

# Semi-automatic cleaning
- Check for titles with different authors of which the names are actually similar, and get the list with authors --> verify the list and run a script to apply the clustering

# Title cleaning
- Start with high threshold (95), lower it gradually to 80

