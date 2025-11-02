from utils import count_money

if __name__ == "__main__":
    image_path = "IMG_7574.jpg"

    try:
        total, breakdown = count_money(image_path, debug=True) # breakdown → dictionnaire avec le nombre de pièces par valeur
        print(f"Final total: {total} DH")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the image path is correct and the image exists.")