import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import re

# ================================
# CONFIGURATION
# ================================

# URL CORRECTE pour la catégorie Corps avec pagination
BASE_URL = "https://www.parashop.tn/nos-complements-alimentaires?page="

# Nom du fichier Excel de sortie
OUTPUT_FILE = "data_parashop/produits_parashop_complements-alimentaires.xlsx"

# Informations fixes pour le dataset
CATEGORIE = "Complements Alimentaires"
GENRE = "Femme / Homme"
NOM_PARAPHARMACIE = "Parashop"
SITE_WEB = "www.parashop.tn"

# Délai entre les requêtes (en secondes)
DELAY_SECONDS = 2

# En-têtes pour simuler un navigateur
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'fr-FR,fr;q=0.9,en-US;q=0.8,en;q=0.7',
}

# ================================
# FONCTION DE SCRAPING
# ================================

def scrape_parashop(start_page=1, end_page=10):  # CHANGÉ: de 4 à 10 pages
    """
    Scrape les produits de la catégorie Corps sur Parashop.tn
    """
    
    all_products = []
    
    for page_num in range(start_page, end_page + 1):
        print(f"📄 Traitement de la page {page_num}...")
        
        # Construction de l'URL
        url = f"{BASE_URL}{page_num}"
        print(f"   URL: {url}")
        
        try:
            # Récupération de la page
            response = requests.get(url, headers=HEADERS, timeout=15)
            response.raise_for_status()
            
            # Vérification du contenu
            if len(response.text) < 10000:
                print(f"   ⚠️  Page trop courte, possible blocage ou redirection")
                continue
            
            # Analyse du HTML
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # ===========================================
            # RECHERCHE DES PRODUITS - Sélecteurs spécifiques à Parashop
            # ===========================================
            
            # ESSAI 1: Sélecteur principal des produits
            products = soup.find_all('div', class_='product-thumb')
            
            # ESSAI 2: Si le premier ne fonctionne pas
            if not products:
                products = soup.find_all('div', class_='product-grid-item')
            
            # ESSAI 3: Autre sélecteur possible
            if not products:
                products = soup.find_all('div', class_='product-layout')
            
            # ESSAI 4: Sélecteur plus générique
            if not products:
                # Cherche tout élément contenant 'product' dans la classe
                all_divs = soup.find_all('div')
                products = [div for div in all_divs if 'product' in str(div.get('class', '')).lower()]
            
            print(f"   🔍 {len(products)} produits potentiels trouvés")
            
            if not products:
                print(f"   ❌ Aucun produit identifié")
                print(f"   ℹ️  Essayons une autre méthode d'extraction...")
                
                # Méthode alternative: chercher par structure commune
                extract_products_alternative(soup, all_products)
                time.sleep(DELAY_SECONDS)
                continue
            
            # Extraction des données pour chaque produit
            product_count = 0
            for product in products:
                try:
                    product_data = extract_product_data(product)
                    if product_data and product_data["Nom produit"] != "NON TROUVÉ":
                        all_products.append(product_data)
                        product_count += 1
                        print(f"    ✓ {product_count}. {product_data['Nom produit'][:40]}... - {product_data['Prix de vente']}")
                        
                except Exception as e:
                    print(f"    ✗ Erreur sur un produit: {str(e)[:100]}...")
                    continue
            
            print(f"   ✅ {product_count} produits extraits de la page {page_num}")
            
            # Pause entre les pages
            time.sleep(DELAY_SECONDS)
            
        except requests.RequestException as e:
            print(f"❌ Erreur réseau pour la page {page_num}: {e}")
            break
        except Exception as e:
            print(f"❌ Erreur inattendue: {e}")
            break
    
    return all_products

def extract_product_data(product):
    """
    Extrait les données d'un produit individuel
    """
    
    # 1. NOM DU PRODUIT
    name = "NON TROUVÉ"
    name_selectors = [
        product.find('h4'),
        product.find('h3'),
        product.find('h2'),
        product.find('div', class_='name'),
        product.find('div', class_='caption'),
        product.find('a', class_='product-link')
    ]
    
    for selector in name_selectors:
        if selector and selector.text.strip():
            name = selector.text.strip()
            break
    
    # 2. PRIX
    price = "NON TROUVÉ"
    price_selectors = [
        product.find('p', class_='price'),
        product.find('div', class_='price'),
        product.find('span', class_='price-new'),
        product.find('span', class_='price'),
        product.find(class_=re.compile(r'.*price.*'))
    ]
    
    for selector in price_selectors:
        if selector and selector.text.strip():
            price_text = selector.text.strip()
            # Nettoyage du prix
            price_match = re.search(r'[\d,\.]+', price_text.replace(' ', ''))
            if price_match:
                price = price_match.group()
                # Format standard: remplacer virgule par point si nécessaire
                price = price.replace(',', '.')
            break
    
    # Si on a trouvé un produit valide
    if name != "NON TROUVÉ":
        return {
            "Nom produit": name,
            "Prix de vente": price,
            "Catégorie": CATEGORIE,
            "Genre": GENRE,
            "Nom de parapharmacie": NOM_PARAPHARMACIE,
            "Siteweb": SITE_WEB
        }
    
    return None

def extract_products_alternative(soup, all_products):
    """
    Méthode alternative d'extraction si les sélecteurs normaux échouent
    """
    # Cherche tous les liens qui pourraient être des produits
    product_links = soup.find_all('a', href=re.compile(r'/product/|/produit/|/item/'))
    
    for link in product_links[:20]:  # Limite à 20 pour éviter trop de requêtes
        try:
            # Récupère le texte du lien ou du parent
            name = link.text.strip()
            if len(name) > 3 and not name.isdigit():
                # Cherche un prix près de ce lien
                parent = link.parent
                price_elem = parent.find(text=re.compile(r'\d+[\.,]\d+'))
                price = price_elem.strip() if price_elem else "NON TROUVÉ"
                
                product_data = {
                    "Nom produit": name,
                    "Prix de vente": price,
                    "Catégorie": CATEGORIE,
                    "Genre": GENRE,
                    "Nom de parapharmacie": NOM_PARAPHARMACIE,
                    "Siteweb": SITE_WEB
                }
                all_products.append(product_data)
                
        except:
            continue

def save_to_excel(products, filename):
    """
    Sauvegarde les produits dans un fichier Excel
    """
    if not products:
        print("❌ Aucune donnée à sauvegarder !")
        return False
    
    try:
        df = pd.DataFrame(products)
        
        # Réorganisation des colonnes
        columns_order = ["Nom produit", "Prix de vente", "Catégorie", "Genre", 
                        "Nom de parapharmacie", "Siteweb"]
        df = df[columns_order]
        
        # Sauvegarde
        df.to_excel(filename, index=False, engine='openpyxl')
        
        print(f"\n{'='*50}")
        print(f"✅ FICHIER EXCEL CRÉÉ AVEC SUCCÈS !")
        print(f"📁 Nom: {filename}")
        print(f"📊 Total produits: {len(df)}")
        print(f"💾 Taille: {len(str(df)) // 1024} Ko")
        print(f"{'='*50}")
        
        # Aperçu
        print("\n📋 APERÇU DES PREMIERS PRODUITS:")
        print(df.head(10).to_string(index=False))
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur lors de la sauvegarde Excel: {e}")
        return False

# ================================
# EXÉCUTION PRINCIPALE
# ================================

if __name__ == "__main__":
    print("🚀 DÉMARRAGE DU SCRAPING PARASHOP.TN")
    print("📌 Catégorie: Corps | Pages: 1 à 10")  # CHANGÉ: de 4 à 10
    print("=" * 60)
    
    # Scraping - CHANGÉ: end_page=10 au lieu de 4
    products_data = scrape_parashop(start_page=1, end_page=10)
    
    # Sauvegarde
    if products_data:
        save_to_excel(products_data, OUTPUT_FILE)
        
        # Statistiques
        print("\n📈 STATISTIQUES:")
        print(f"   Produits uniques: {len(set(p['Nom produit'] for p in products_data))}")
        
        # Prix moyens
        prices = []
        for p in products_data:
            if p['Prix de vente'] != 'NON TROUVÉ':
                try:
                    # Nettoyer le prix
                    price_str = p['Prix de vente'].replace(',', '.')
                    # Supprimer tout ce qui n'est pas chiffre ou point
                    price_str = re.sub(r'[^\d\.]', '', price_str)
                    if price_str and price_str.replace('.', '').isdigit():
                        price_float = float(price_str)
                        prices.append(price_float)
                except:
                    continue
        
        if prices:
            print(f"   Prix min: {min(prices):.2f} DT")
            print(f"   Prix max: {max(prices):.2f} DT")
            print(f"   Prix moyen: {sum(prices)/len(prices):.2f} DT")
            print(f"   Nombre de prix valides: {len(prices)}")
            
    else:
        print("\n❌ Aucune donnée extraite.")
        print("\n🔧 TROUBLESHOOTING:")
        print("   1. Vérifiez votre connexion internet")
        print("   2. Visitez manuellement: https://www.parashop.tn/corps")
        print("   3. Le site peut bloquer les robots (essayez avec Selenium)")
        print("   4. Inspectez la page (F12) et cherchez 'product-thumb' ou 'product-grid'")
        
        # Solution alternative avec Selenium
        print("\n🛠️  SOLUTION ALTERNATIVE AVEC SELENIUM:")
        print("""
   from selenium import webdriver
   from selenium.webdriver.common.by import By
   import time
   
   driver = webdriver.Chrome()
   
   for page in range(1, 11):  # Pages 1 à 10
       url = f'https://www.parashop.tn/corps?page={page}'
       driver.get(url)
       time.sleep(3)
       # Extraire les données ici
       
   driver.quit()
        """)