import pandas as pd
import gspread
import re
import logging
from numbers import Real

# Configure logging
logging.basicConfig(level=logging.ERROR)

MAX_CELL_CHARS = 50_000

class GoogleSheetCRUD:
    def __init__(self, json_creds, file_name):
        """
        Initializes the Google Sheet CRUD object.

        Args:
            json_creds (dict): Dict of the service account credentials JSON file.
            file_name (str): Name of the Google Sheet file.
        """
        self.json_creds = json_creds
        self.client = self._authorize()
        self.file_name = file_name
        self.sheet_file = self._open_file(self.file_name)

    def get_worksheet(self, worksheet_name):
        """
        Gets the worksheet from the Google Sheet file.

        Args:
            worksheet_name (str): Name of the worksheet.

        Returns:
            pd.DataFrame: Google Sheet data.
        """
        
        try:
            worksheet = self.sheet_file.worksheet(worksheet_name)
            data = worksheet.get_all_records()
            df = pd.DataFrame(data)
            return df
        except Exception as e:
            logging.error(f"Error reading tab to DataFrame: {e}")
            return pd.DataFrame()
    
    def write_worksheet(
        self, 
        worksheet_name, dataframe, 
        include_column_header=True, row=1, col=1,
        allow_formulas=True, string_escaping='default',
    ):
        """
        Updates the worksheet with the given dataframe.

        Args:
            worksheet_name (str): Name of the worksheet.
            dataframe (pd.DataFrame): Data to update the worksheet with.
            include_column_header (bool): whether to write df.columns as the first row
            row, col (int): 1-based start cell in the sheet
            allow_formulas (bool): if True, interprets `=foo` as a formula in
                    cell values; otherwise all text beginning with `=` is escaped
                    to avoid its interpretation as a formula. Defaults to True.
            string_escaping (str): determines when string values are escaped as text
                    literals (by adding an initial `'` character) in requests to Sheets API.
                    Four parameter values are accepted:
                    - 'default': only escape strings starting with a literal `'`
                                character
                    - 'off': escape nothing; cell values starting with a `'` will be
                            interpreted by sheets as an escape character followed by
                            a text literal.
                    - 'full': escape all string values
                    - any callable object: will be called once for each cell's string
                            value; if return value is true, string will be escaped
                            with preceding `'` (A useful technique is to pass a
                            regular expression bound method, e.g.
                            `re.compile(r'^my_regex_.*$').search`.)
                    The escaping done when allow_formulas=False (escaping string values
                    beginning with `=`) is unaffected by this parameter's value.
                    Default value is `'default'`.
        """
        try:
            worksheet = self.sheet_file.worksheet(worksheet_name)

            # 1) sanitize
            df = dataframe.copy() #.fillna('').astype(str) # Fill NaN values with empty string
            
            # 2) clear & resize the sheet
            n_rows, n_cols = df.shape
            if include_column_header:
                n_rows += 1
            worksheet.clear()
            worksheet.resize(rows=n_rows, cols=n_cols)

            # 3) fetch a big range of Cell objects
            end_row = row + n_rows - 1
            end_col = col + n_cols - 1
            cell_list = worksheet.range(row, col, end_row, end_col)
            
            # 4) flatten header + data into one list
            values = []
            if include_column_header:
                values.extend(df.columns.tolist())
            for row_values in df.values.tolist():
                values.extend(row_values)
            
            # 5) assign each cell.value and batch‐update
            for cell, value in zip(cell_list, values):
                temp_cell_val = self._cellrepr(value, allow_formulas, string_escaping)
                if (isinstance(value, str)) and (len(temp_cell_val) > MAX_CELL_CHARS):
                    cell.value = temp_cell_val[:MAX_CELL_CHARS-10] + '...(trunc)' # truncate long string to max 50k chars
                else :
                    cell.value = temp_cell_val
            worksheet.update_cells(cell_list)

        except Exception as e:
            logging.error(f"Error updating worksheet: {e}")
    ## Old version of write worksheet
    # def write_worksheet(self, worksheet_name, dataframe):
    #     """
    #     Updates the worksheet with the given dataframe.

    #     Args:
    #         worksheet_name (str): Name of the worksheet.
    #         dataframe (pd.DataFrame): Data to update the worksheet with.
    #     """
    #     try:
    #         # dataframe = dataframe.fillna('') # Fill NaN values with empty string
    #         worksheet = self.sheet_file.worksheet(worksheet_name)
    #         worksheet.clear()
    #         worksheet.resize(rows=dataframe.shape[0]+1, cols=dataframe.shape[1])
    #         worksheet.update([dataframe.columns.values.tolist()] + dataframe.values.tolist())
    #     except Exception as e:
    #         logging.error(f"Error updating worksheet: {e}")
    
    def add_worksheet(self, worksheet_name, dataframe):
        """
        Creates a new worksheet with the given dataframe.

        Args:
            worksheet_name (str): Name of the new worksheet.
            dataframe (pd.DataFrame): Data to create the worksheet with.
        """
        try:
            self.sheet_file.add_worksheet(worksheet_name, rows=dataframe.shape[0]+1, cols=dataframe.shape[1])
            self.write_worksheet(worksheet_name, dataframe)
        except Exception as e:
            logging.error(f"Error creating worksheet: {e}")
    
    def delete_worksheet(self, worksheet_name): 
        """
        Deletes the worksheet.

        Args:
            worksheet_name (str): Name of the worksheet.
        """
        try:
            worksheet = self.sheet_file.worksheet(worksheet_name)
            self.sheet_file.del_worksheet(worksheet)
        except Exception as e:
            logging.error(f"Error deleting worksheet: {e}")
    
    def append_worksheet(self, worksheet_name, dataframe, key_columns=None):
        """
        Appends the worksheet with the given dataframe.

        Args:
            worksheet_name (str): Name of the worksheet.
            dataframe (pd.DataFrame): Data to append the worksheet with.
        """
        try:
            current_df = self.get_worksheet(worksheet_name)
            if key_columns is None:
                new_df = pd.concat([current_df, dataframe], ignore_index=True, sort=False)
            else:
                new_df = pd.concat([current_df, dataframe], ignore_index=True, sort=False).drop_duplicates(subset=key_columns, keep='last')
            self.write_worksheet(worksheet_name, new_df)
        except Exception as e:
            logging.error(f"Error appending worksheet: {e}")
    
    def _escaped_string(self, value, string_escaping):
        if value in (None, ""):
            return ""
        if string_escaping == "default":
            if value.startswith("'"):
                return "'%s" % value
        elif string_escaping == "off":
            return value
        elif string_escaping == "full":
            return "'%s" % value
        elif callable(string_escaping):
            if string_escaping(value):
                return "'%s" % value
        else:
            raise ValueError(
                "string_escaping parameter must be one of: "
                "'default', 'off', 'full', any callable taking one parameter"
            )
        return value
    
    def _cellrepr(self, value, allow_formulas, string_escaping):
        """
        Get a string representation of dataframe value.

        :param :value: the value to represent
        :param :allow_formulas: if True, allow values starting with '='
                to be interpreted as formulas; otherwise, escape
                them with an apostrophe to avoid formula interpretation.
        """
        if pd.isnull(value) is True:
            return ""
        if isinstance(value, Real):
            return value
        if not isinstance(value, str):
            value = str(value)

        if (not allow_formulas) and value.startswith("="):
            return "'%s" % value
        else:
            return self._escaped_string(value, string_escaping)
    
    def _open_file(self, file_name):
        """
        Opens the Google Sheet file.

        Args:
            file_name (str): Name of the Google Sheet file. Can be either the file name, file ID, or URL.

        Returns:
            gspread.Spreadsheet: Google Sheet file.
        """
        id_regex = "[a-zA-Z0-9-_]{44}"
        url_path = "docs.google.com/spreadsheet"

        if re.match(id_regex, file_name):
            open_func = self.client.open_by_key
        elif url_path in file_name:
            open_func = self.client.open_by_url
        else:
            open_func = self.client.open

        return open_func(file_name)
    
    def _authorize(self):
        """
        Authorizes the gspread client.

        Returns:
            gspread.Client: Authorized gspread client.
        """
        gc = gspread.service_account_from_dict(self.json_creds)
        return gc