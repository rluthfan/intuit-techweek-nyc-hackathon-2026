from .google_sheet_crud import GoogleSheetCRUD
import pandas as pd

def get_gsheet(
    file_name: str,
    worksheet_name: str,
    json_creds: dict,
) -> pd.DataFrame:
    gsheet_file = GoogleSheetCRUD(
        json_creds=json_creds,
        file_name=file_name,
    )
    
    worksheet_df = gsheet_file.get_worksheet(worksheet_name)
    
    return worksheet_df

def delete_gsheet(
    file_name: str,
    worksheet_name: str,
    json_creds: dict,
):
    gsheet_file = GoogleSheetCRUD(
        json_creds=json_creds,
        file_name=file_name,
    )

    gsheet_file.delete_worksheet(worksheet_name)

def add_gsheet(
    df: pd.DataFrame,
    file_name: str,
    worksheet_name: str,
    json_creds: dict,
):
    gsheet_file = GoogleSheetCRUD(
        json_creds=json_creds,
        file_name=file_name,
    )
    
    gsheet_file.add_worksheet(worksheet_name, df)

def write_gsheet(
    df: pd.DataFrame,
    file_name: str,
    worksheet_name: str,
    json_creds: dict,
):
    gsheet_file = GoogleSheetCRUD(
        json_creds=json_creds,
        file_name=file_name,
    )
    
    gsheet_file.write_worksheet(worksheet_name, df)

def append_gsheet(
    df: pd.DataFrame,
    file_name: str,
    worksheet_name: str,
    json_creds: dict,
    key_columns: list = None,
):
    gsheet_file = GoogleSheetCRUD(
        json_creds=json_creds,
        file_name=file_name,
    )
    
    if key_columns is None:
        gsheet_file.append_worksheet(worksheet_name, df)
    else:
        gsheet_file.append_worksheet(worksheet_name, df, key_columns=key_columns)